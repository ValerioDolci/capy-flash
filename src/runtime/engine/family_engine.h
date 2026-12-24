#pragma once

// The EngineFamily over a family's ModelInstance: the common Engine cores (EngineCore for
// generation, CausalScoreCore for scoring) and the family's Frontend behind them.

#include "core/device.h"
#include "core/startup.h"
#include "runtime/engine/causal_score_core.h"
#include "runtime/engine/context_cache/context_cost.h"
#include "runtime/engine/engine_core.h"
#include "runtime/engine/engine_family.h"
#include "runtime/engine/model_startup.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::runtime {

template <class Instance>
class FamilyEngine : public EngineFamily {
public:
    using GenerationCore = EngineCore<Instance>;
    using ScoringCore    = CausalScoreCore<Instance>;
    using PreparedPrompt = typename Instance::ModelContract::PreparedPrompt;

    // `name` is the family's name in messages. `execution` outlives the family.
    FamilyEngine(std::string name, const EngineOptions& options, ExecutionContext& execution,
                 ConstructedModel<Instance> constructed)
        : name_(std::move(name)), execution_(execution), device_(execution.primary()),
          active_(std::move(constructed.instance)), load_(std::move(constructed.load)) {
        StartupPhaseScope finalize_phase(options.startup_observer, StartupPhase::EngineFinalize);
        if (options.purpose == EnginePurpose::CausalScoring) {
            scoring_ = std::make_unique<ScoringCore>(*active_, device_);
        } else {
            generation_ = std::make_unique<GenerationCore>(*active_, device_, options,
                                                           std::move(constructed.context_cost));
        }
        finalize_phase.complete();
    }

    // The worker thread stops and every device drains before the instance frees their memory.
    ~FamilyEngine() noexcept override {
        device_.bind_to_current_thread_noexcept();
        generation_.reset();
        scoring_.reset();
        try {
            synchronize_ranks(execution_);
        } catch (...) {}
    }

    const LoadSummary& load_summary() const noexcept override { return load_; }

    ModelSamplingDefaults sampling_defaults() const override {
        return active_->frontend.sampling_defaults();
    }

    MemorySummary memory_summary() const override {
        return generation_ != nullptr ? generation_->memory_summary() : scoring_->memory_summary();
    }

    MediaCacheSummary media_cache_summary() const override {
        return active_->frontend.media_cache_summary();
    }

    RuntimeStats runtime_stats() const override {
        return generation_ != nullptr ? generation_->runtime_stats() : scoring_->runtime_stats();
    }

    bool is_available() const override {
        return generation_ != nullptr ? generation_->is_available() : scoring_->is_available();
    }

    void reset_memory_peaks() noexcept override {
        if (generation_ != nullptr) {
            generation_->reset_memory_peaks();
        } else {
            scoring_->reset_memory_peaks();
        }
    }

    EnginePrompt prepare(PromptInput input, const PreparationControl& control) const override {
        auto prepared           = active_->frontend.prepare(std::move(input), control);
        const SamplingMode mode = prepared.summary().starts_in_reasoning
                                      ? SamplingMode::Thinking
                                      : SamplingMode::NonThinking;
        return engine_prompt(std::move(prepared), mode);
    }

    EnginePrompt prepare_tokens(std::vector<TokenId> token_ids,
                                bool allow_prefix_identity) const override {
        require_capacity(token_ids.size());
        return engine_prompt(
            active_->frontend.prepare_tokens(std::move(token_ids), allow_prefix_identity),
            SamplingMode::Thinking);
    }

    // The reply began in thinking: its continuation keeps the thinking-mode sampling defaults.
    EnginePrompt prepare_continuation(PromptInput input, std::span<const TokenId> appended,
                                      const PreparationControl& control) const override {
        return engine_prompt(
            active_->frontend.prepare_continuation(std::move(input), appended, control),
            SamplingMode::Thinking);
    }

    std::uint32_t count_tokens(PromptInput input,
                               const PreparationControl& control) const override {
        return active_->frontend.count_tokens(std::move(input), control);
    }

    std::vector<TokenId> tokenize_text(std::string_view text) const override {
        return active_->frontend.tokenize_text(text);
    }

    std::string detokenize_text(std::span<const TokenId> token_ids) const override {
        return active_->frontend.detokenize_text(token_ids);
    }

    ReasoningGuardTokens reasoning_guard_tokens() const override {
        return active_->frontend.reasoning_guard_tokens();
    }

    std::unique_ptr<EngineSubmission>
    submit(EnginePrompt prompt, ResolvedRequestOptions options, OutputConsumerMode consumer_mode,
           GenerationObservationOptions observation,
           std::chrono::steady_clock::time_point pending_deadline) override {
        if (generation_ == nullptr) {
            throw std::logic_error("Engine generation core is unavailable");
        }
        const double prepare_seconds = prompt.preparation.seconds;
        return std::make_unique<Submission>(
            generation_->submit(own_prompt(prompt), prompt.summary, prepare_seconds,
                                std::move(options), consumer_mode, observation, pending_deadline));
    }

    std::vector<float> score(EnginePrompt prompt, std::uint32_t first_target) override {
        if (scoring_ == nullptr) { throw std::logic_error("Engine scoring core is unavailable"); }
        std::vector<float> result = scoring_->score(own_prompt(prompt), first_target);
        if (result.size() != prompt.summary.prompt_tokens - first_target) {
            throw std::logic_error("target Program returned an invalid causal score count");
        }
        return result;
    }

    void persist_context_cache() noexcept override {
        if (generation_ != nullptr) { generation_->persist_context_cache(); }
    }

    void configure_reasoning_eos_guard(bool enabled) override {
        if (enabled) { throw std::invalid_argument(name_ + " has no reasoning EOS guard"); }
    }

protected:
    [[nodiscard]] Instance& instance() noexcept { return *active_; }

private:
    class Prompt final : public FamilyPrompt {
    public:
        explicit Prompt(PreparedPrompt prepared) : value(std::move(prepared)) {}

        std::span<const TokenId> token_ids() const noexcept override { return value.token_ids(); }

        PreparedPrompt value;
    };

    class Submission final : public EngineSubmission {
    public:
        explicit Submission(typename GenerationCore::Submission submission)
            : value_(std::move(submission)) {}

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) override {
            return value_.wait(sink, cancellation);
        }

        std::uint64_t request_id() const noexcept override { return value_.request_id(); }

    private:
        typename GenerationCore::Submission value_;
    };

    void require_capacity(std::size_t prompt_tokens) const {
        if (prompt_tokens > active_->capacity) {
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                               context_length_message(prompt_tokens, active_->capacity));
        }
    }

    [[nodiscard]] EnginePrompt engine_prompt(PreparedPrompt prepared, SamplingMode mode) const {
        const PromptSummary summary = prepared.summary();
        require_capacity(summary.prompt_tokens);
        const PromptPreparationStats preparation = prepared.preparation_stats();
        return {.summary       = summary,
                .preparation   = preparation,
                .sampling_mode = mode,
                .value         = std::make_unique<Prompt>(std::move(prepared))};
    }

    [[nodiscard]] PreparedPrompt own_prompt(EnginePrompt& prompt) const {
        auto* own = dynamic_cast<Prompt*>(prompt.value.get());
        if (own == nullptr) {
            throw std::invalid_argument("PreparedPrompt was not prepared by this model family (" +
                                        name_ + ")");
        }
        return std::move(own->value);
    }

    const std::string name_;
    ExecutionContext& execution_;
    DeviceContext& device_;
    std::unique_ptr<Instance> active_;
    const LoadSummary load_;
    // One of the two, by EngineOptions::purpose.
    std::unique_ptr<GenerationCore> generation_;
    std::unique_ptr<ScoringCore> scoring_;
};

} // namespace ninfer::runtime
