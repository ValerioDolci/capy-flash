#pragma once

// What ninfer::Engine asks of the model it loaded: one interface, implemented once over a family's
// ModelInstance (runtime/engine/family_engine.h) and chosen once at startup from the table of
// models/families.cpp. Engine keeps the family-independent request handling: option resolution,
// limits, the zero-output path, handles.

#include "ninfer/types.h"
#include "runtime/contract/request.h"

#include <chrono>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::runtime {

// The family's own prepared prompt behind ninfer::PreparedPrompt.
class FamilyPrompt {
public:
    virtual ~FamilyPrompt()                                                   = default;
    [[nodiscard]] virtual std::span<const TokenId> token_ids() const noexcept = 0;
};

// A prepared prompt with what ninfer::PreparedPrompt publishes about it.
struct EnginePrompt {
    PromptSummary summary;
    PromptPreparationStats preparation;
    SamplingMode sampling_mode = SamplingMode::Thinking;
    std::unique_ptr<FamilyPrompt> value;
};

// One submitted request behind ninfer::GenerationHandle. Destroying it before wait() cancels the
// request.
class EngineSubmission {
public:
    virtual ~EngineSubmission()                                                           = default;
    virtual GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) = 0;

    // The Engine's id of the request (RuntimeStats::active_requests); 0 for one that never entered
    // the Engine's queue.
    [[nodiscard]] virtual std::uint64_t request_id() const noexcept { return 0; }
};

class EngineFamily {
public:
    virtual ~EngineFamily() = default;

    [[nodiscard]] virtual const LoadSummary& load_summary() const noexcept = 0;
    [[nodiscard]] virtual ModelSamplingDefaults sampling_defaults() const  = 0;
    [[nodiscard]] virtual MemorySummary memory_summary() const             = 0;
    [[nodiscard]] virtual MediaCacheSummary media_cache_summary() const    = 0;
    [[nodiscard]] virtual RuntimeStats runtime_stats() const               = 0;
    [[nodiscard]] virtual bool is_available() const                        = 0;
    virtual void reset_memory_peaks() noexcept                             = 0;

    // A prompt longer than the Engine's max_context throws RequestError ContextLengthExceeded.
    [[nodiscard]] virtual EnginePrompt prepare(PromptInput input,
                                               const PreparationControl& control) const = 0;
    [[nodiscard]] virtual EnginePrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                      bool allow_prefix_identity) const = 0;
    [[nodiscard]] virtual EnginePrompt
    prepare_continuation(PromptInput input, std::span<const TokenId> appended,
                         const PreparationControl& control) const                               = 0;
    [[nodiscard]] virtual std::uint32_t count_tokens(PromptInput input,
                                                     const PreparationControl& control) const   = 0;
    [[nodiscard]] virtual std::vector<TokenId> tokenize_text(std::string_view text) const       = 0;
    [[nodiscard]] virtual std::string detokenize_text(std::span<const TokenId> token_ids) const = 0;
    [[nodiscard]] virtual ReasoningGuardTokens reasoning_guard_tokens() const                   = 0;

    // `prompt` comes from this family's prepare calls.
    [[nodiscard]] virtual std::unique_ptr<EngineSubmission>
    submit(EnginePrompt prompt, ResolvedRequestOptions options, OutputConsumerMode consumer_mode,
           GenerationObservationOptions observation,
           std::chrono::steady_clock::time_point pending_deadline) = 0;
    // log p of every token of `prompt` from first_target on (EnginePurpose::CausalScoring).
    [[nodiscard]] virtual std::vector<float> score(EnginePrompt prompt,
                                                   std::uint32_t first_target) = 0;

    // Disk tier of the context cache: writes the retained conversations at a clean shutdown; does
    // nothing without one.
    virtual void persist_context_cache() noexcept = 0;

    // What only some families have. The defaults are a family without it.

    // Turning the guard on throws std::invalid_argument when the model has none.
    virtual void configure_reasoning_eos_guard(bool enabled) = 0;

    [[nodiscard]] virtual std::uint64_t reasoning_eos_guard_replacements() const noexcept {
        return 0;
    }

    // The host-mapped weights' bytes for the next Engine of the same artifact; null when there are
    // none to keep.
    [[nodiscard]] virtual std::shared_ptr<artifact::RetainedHostWeights> release_host_weights() {
        return nullptr;
    }

protected:
    EngineFamily()                               = default;
    EngineFamily(const EngineFamily&)            = delete;
    EngineFamily& operator=(const EngineFamily&) = delete;
};

} // namespace ninfer::runtime
