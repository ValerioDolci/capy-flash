#include "ninfer/engine.h"

#include "artifact/reader.h"
#include "core/device.h"
#include "core/device_scope.h"
#include "core/nvtx.h"
#include "core/startup.h"
#include "models/families.h"
#include "ninfer/ops/allreduce.h"
#include "runtime/contract/request.h"
#include "runtime/contract/sampling.h"
#include "runtime/engine/engine_family.h"
#include "runtime/engine/engine_options.h"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <utility>

namespace ninfer {
namespace {

// One DeviceContext per tensor-parallel rank (normalized options.devices), rank 0 current. At tp 2
// direct peer access is enabled when both directions support it; otherwise the collectives copy
// through CUDA's host-staged transfer, which is equally correct. `peer_access` receives which.
ExecutionContext initialize_execution(const EngineOptions& options, bool& peer_access) {
    StartupPhaseScope phase(options.startup_observer, StartupPhase::CudaInitialize);
    ExecutionContext execution(options.devices);
    peer_access = execution.tp == 2 && ops::enable_peer_access(execution);
    phase.complete();
    return execution;
}

runtime::ResolvedRequestOptions resolve_request_options(const ModelSamplingDefaults& defaults,
                                                        SamplingMode mode, RequestOptions options) {
    if (options.execution.thinking.budget && *options.execution.thinking.budget == 0) {
        throw std::invalid_argument("thinking budget must be positive");
    }
    runtime::ResolvedRequestOptions resolved;
    resolved.execution.sampling =
        runtime::resolve_sampling(defaults, mode, options.execution.sampling);
    resolved.execution.requested_output_tokens = options.execution.requested_output_tokens;
    resolved.execution.allow_prefix_reuse      = options.execution.allow_prefix_reuse;
    resolved.execution.thinking                = options.execution.thinking;
    resolved.stop                              = std::move(options.stop);
    resolved.output                            = options.output;
    resolved.constraint                        = std::move(options.constraint);
    resolved.tool_choice                       = std::move(options.tool_choice);
    return resolved;
}

} // namespace

class PreparedPrompt::Impl {
public:
    explicit Impl(runtime::EnginePrompt prepared) : prompt(std::move(prepared)) {}

    runtime::EnginePrompt prompt;
};

PreparedPrompt::PreparedPrompt() noexcept                            = default;
PreparedPrompt::~PreparedPrompt()                                    = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary empty;
    return impl_ != nullptr ? impl_->prompt.summary : empty;
}

const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats empty;
    return impl_ != nullptr ? impl_->prompt.preparation : empty;
}

std::span<const TokenId> PreparedPrompt::token_ids() const noexcept {
    return impl_ != nullptr ? impl_->prompt.value->token_ids() : std::span<const TokenId>{};
}

PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

class GenerationHandle::Impl {
public:
    // `keep_alive` holds the Engine the submission runs in.
    Impl(std::shared_ptr<void> keep_alive, std::unique_ptr<runtime::EngineSubmission> submission,
         ResolvedSamplingParameters sampling)
        : keep_alive_(std::move(keep_alive)), submission_(std::move(submission)),
          request_id_(submission_->request_id()), sampling_(sampling) {}

    [[nodiscard]] std::uint64_t request_id() const noexcept { return request_id_; }

    GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
        return submission_->wait(sink, cancellation);
    }

    [[nodiscard]] const ResolvedSamplingParameters& resolved_sampling() const noexcept {
        return sampling_;
    }

private:
    std::shared_ptr<void> keep_alive_;
    std::unique_ptr<runtime::EngineSubmission> submission_;
    std::uint64_t request_id_ = 0;
    ResolvedSamplingParameters sampling_;
};

GenerationHandle::GenerationHandle() noexcept                              = default;
GenerationHandle::~GenerationHandle()                                      = default;
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;

GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

GenerationHandle::operator bool() const noexcept { return impl_ != nullptr; }

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters empty;
    return impl_ != nullptr ? impl_->resolved_sampling() : empty;
}

std::uint64_t GenerationHandle::request_id() const noexcept {
    return impl_ != nullptr ? impl_->request_id() : 0;
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (impl_ == nullptr) { throw std::logic_error("GenerationHandle is empty"); }
    std::unique_ptr<Impl> impl = std::move(impl_);
    return impl->wait(sink, cancellation);
}

class Engine::Impl {
public:
    explicit Impl(EngineOptions engine_options)
        : options(runtime::normalize_engine_options(std::move(engine_options))),
          execution(initialize_execution(options, peer_access)) {
        nvtx::ScopedRange load_range(nvtx::Name::EngineLoad, nvtx::Category::Runtime);
        const models::ModelFamily& model_family = models::family_of(options.artifact_path);
        if (!options.lora.path.empty() && !model_family.lora) {
            // An artifact that does not open is reported as that, not as a model without LoRA.
            (void)artifact::Reader(options.artifact_path);
            throw std::invalid_argument("--lora: this model takes no LoRA adapter");
        }
        if (options.speculative.head_screen && !model_family.head_screen) {
            (void)artifact::Reader(options.artifact_path);
            throw std::invalid_argument("--head-screen is for NemoChonk Nano (Mistral 5) only");
        }
        family              = model_family.start(options, execution);
        load                = family->load_summary();
        load.cuda_sync_mode = execution.primary().sync_mode();
        load.peer_access    = peer_access;
        sampling_defaults   = family->sampling_defaults();
    }

    EngineOptions options;
    bool peer_access = false;   // Declared before `execution`, whose initializer writes it.
    ExecutionContext execution; // Rank 0 owns scheduling and sampling.
    LoadSummary load;
    ModelSamplingDefaults sampling_defaults;
    std::unique_ptr<runtime::EngineFamily> family; // Destroyed first: it runs on `execution`.
};

Engine::Engine(EngineOptions options) {
    StartupObserver startup_observer = options.startup_observer;
    StartupPhaseScope startup_phase(startup_observer, StartupPhase::EngineStartup);
    impl_ = std::make_shared<Impl>(std::move(options));
    startup_phase.complete();
}

Engine::~Engine()                            = default;
Engine::Engine(Engine&&) noexcept            = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    nvtx::ScopedRange prepare_range(nvtx::Name::FrontendPrepare, nvtx::Category::Runtime);
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return PreparedPrompt(
        std::make_unique<PreparedPrompt::Impl>(impl_->family->prepare(std::move(input), control)));
}

PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_identity) const {
    nvtx::ScopedRange prepare_range(nvtx::Name::FrontendPrepare, nvtx::Category::Runtime,
                                    static_cast<std::uint64_t>(token_ids.size()));
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(
        impl_->family->prepare_tokens(std::move(token_ids), allow_prefix_identity)));
}

PreparedPrompt Engine::prepare_continuation(PromptInput input, std::span<const TokenId> appended,
                                            const PreparationControl& control) const {
    nvtx::ScopedRange prepare_range(nvtx::Name::FrontendPrepare, nvtx::Category::Runtime);
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(
        impl_->family->prepare_continuation(std::move(input), appended, control)));
}

ReasoningGuardTokens Engine::reasoning_guard_tokens() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->family->reasoning_guard_tokens();
}

void Engine::configure_reasoning_eos_guard(bool enabled) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    impl_->family->configure_reasoning_eos_guard(enabled);
}

std::uint64_t Engine::reasoning_eos_guard_replacements() const noexcept {
    return impl_ != nullptr ? impl_->family->reasoning_eos_guard_replacements() : 0;
}

std::vector<TokenId> Engine::tokenize_text(std::string_view text) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->family->tokenize_text(text);
}

std::string Engine::detokenize_text(std::span<const TokenId> token_ids) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->family->detokenize_text(token_ids);
}

std::vector<float> Engine::score_tokens(std::vector<TokenId> tokens, std::uint32_t first_target) {
    nvtx::ScopedRange score_range(nvtx::Name::Score, nvtx::Category::Scoring,
                                  static_cast<std::uint64_t>(tokens.size()));
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::CausalScoring) {
        throw std::logic_error("score_tokens requires a CausalScoring Engine");
    }
    if (tokens.size() < 2 || tokens.size() > impl_->options.max_context) {
        throw std::invalid_argument("score_tokens token count must be in [2,max_context]");
    }
    if (first_target == 0 || first_target >= tokens.size()) {
        throw std::invalid_argument("score_tokens first_target must be in [1,token_count-1]");
    }
    PreparedPrompt prompt = prepare_tokens(std::move(tokens), false);
    return impl_->family->score(std::move(prompt.impl_->prompt), first_target);
}

std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->family->count_tokens(std::move(input), control);
}

ModelSamplingDefaults Engine::sampling_defaults() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->sampling_defaults;
}

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                OutputConsumerMode consumer_mode,
                                GenerationObservationOptions observation,
                                std::chrono::steady_clock::time_point pending_deadline) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::Generation) {
        throw std::logic_error("submit requires a Generation Engine");
    }
    if (prompt.impl_ == nullptr) { throw std::invalid_argument("PreparedPrompt is empty"); }
    if (observation.live_timings) { observation.phase_timings = true; }
    if (consumer_mode != OutputConsumerMode::Streaming &&
        (observation.live_timings || observation.prompt_progress)) {
        throw std::invalid_argument("live generation observations require a Streaming consumer");
    }

    runtime::ResolvedRequestOptions resolved_options = resolve_request_options(
        impl_->sampling_defaults, prompt.impl_->prompt.sampling_mode, std::move(options));
    resolved_options.execution.accepted_length_steps   = observation.accepted_length_steps;
    const ResolvedSamplingParameters resolved_sampling = resolved_options.execution.sampling;

    const PromptSummary prompt_summary = prompt.impl_->prompt.summary;
    if (prompt_summary.prompt_tokens > impl_->options.max_context) {
        throw RequestError(
            RequestErrorKind::ContextLengthExceeded,
            context_length_message(prompt_summary.prompt_tokens, impl_->options.max_context));
    }
    // The answer reserve: a reply that may think and has no budget closes its thinking early
    // enough for the answer to fit in its output limit (the same limit EngineCore enforces).
    ThinkingControlOptions& thinking = resolved_options.execution.thinking;
    if (!thinking.budget && thinking.answer_reserve && prompt_summary.may_reason()) {
        const std::uint32_t output_limit =
            std::min(resolved_options.execution.requested_output_tokens,
                     impl_->options.max_context - prompt_summary.prompt_tokens + 1U);
        thinking.budget = answer_reserve_budget(output_limit, *thinking.answer_reserve);
    }
    if (resolved_options.execution.requested_output_tokens == 0) {
        struct ImmediateSubmission final : runtime::EngineSubmission {
            GenerationResult result;
            OutputConsumerMode consumer_mode = OutputConsumerMode::Aggregate;

            GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) override {
                const bool streaming = consumer_mode == OutputConsumerMode::Streaming;
                if (streaming != (sink != nullptr)) {
                    throw std::invalid_argument(
                        "GenerationHandle wait sink does not match its submitted consumer mode");
                }
                if (cancellation.requested()) { result.finish_reason = FinishReason::Cancelled; }
                return std::move(result);
            }
        };

        const double prepare_seconds = prompt.impl_->prompt.preparation.seconds;
        auto immediate               = std::make_unique<ImmediateSubmission>();
        immediate->consumer_mode     = consumer_mode;

        immediate->result.prompt                     = prompt_summary;
        immediate->result.finish_reason              = FinishReason::OutputLimit;
        immediate->result.thinking.configured_budget = resolved_options.execution.thinking.budget;
        immediate->result.timings.prepare_seconds    = prepare_seconds;
        immediate->result.timings.total_seconds      = prepare_seconds;
        prompt.impl_.reset();
        return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
            impl_, std::move(immediate), resolved_sampling));
    }

    return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
        impl_,
        impl_->family->submit(std::move(prompt.impl_->prompt), std::move(resolved_options),
                              consumer_mode, observation, pending_deadline),
        resolved_sampling));
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    const OutputConsumerMode consumer_mode =
        sink != nullptr ? OutputConsumerMode::Streaming : OutputConsumerMode::Aggregate;
    return submit(std::move(prompt), std::move(options), consumer_mode, {})
        .wait(sink, cancellation);
}

const EngineOptions& Engine::options() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->options;
}

LoadSummary Engine::load_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->load;
}

MemorySummary Engine::memory_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->family->memory_summary();
}

MediaCacheSummary Engine::media_cache_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->family->media_cache_summary();
}

RuntimeStats Engine::runtime_stats() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->family->runtime_stats();
}

bool Engine::is_available() const { return impl_ != nullptr && impl_->family->is_available(); }

std::shared_ptr<artifact::RetainedHostWeights> Engine::release_host_weights() {
    return impl_ != nullptr ? impl_->family->release_host_weights() : nullptr;
}

void Engine::persist_context_cache() noexcept {
    if (impl_ == nullptr) { return; }
    // The save copies active KV from host records, which must be device-addressable pinned memory
    // (cudaPointerGetAttributes): only true on a thread with a CUDA context current. A thread
    // that never selected a device (the HTTP handler of POST /unload, the idle-unload thread)
    // has none, and every save failed there.
    std::optional<ScopedCurrentDevice> current;
    try {
        current.emplace(impl_->execution.primary().device);
    } catch (...) { return; }
    impl_->family->persist_context_cache();
}

void Engine::reset_memory_peaks() noexcept {
    if (impl_ != nullptr) { impl_->family->reset_memory_peaks(); }
}

} // namespace ninfer
