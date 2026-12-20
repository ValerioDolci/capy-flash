#pragma once

#include "models/mistral5/frontend/output_session.h"
#include "models/mistral5/resources.h"
#include "ninfer/types.h"
#include "runtime/contract/request.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::mistral5 {

// The sampling Mistral recommends for the model (temperature 1.0, top_p 1.0, min_p 0.005), the
// same with and without reasoning.
[[nodiscard]] ModelSamplingDefaults default_sampling();

struct FrontendOptions {
    std::uint32_t max_context = 2'048;
    // The model's prefill splits at the prompt's rewrite frontiers (Qwen 3.5's
    // FrontendOptions::prefill_splits_at_rewrite_frontiers): without it, a private anchor before a
    // later message keeps its message boundary.
    bool prefill_splits_at_rewrite_frontiers = true;
    // Images (frontend/processor.h); without Vision a prompt with media is refused.
    bool vision_enabled                    = false;
    std::size_t media_cache_bytes          = kDefaultMediaCacheBytes;
    std::size_t media_live_bytes           = kDefaultMediaLiveBytes;
    std::uint32_t media_preprocess_threads = 0;
    std::uint32_t max_item_vision_tokens   = 3025;
    std::uint32_t max_prompt_vision_tokens = kDefaultMaxPromptVisionTokens;
};

struct PreparedPromptData;
class Frontend;
class PreparedPromptAccess;

class PreparedPrompt {
public:
    PreparedPrompt() noexcept;
    ~PreparedPrompt();
    PreparedPrompt(PreparedPrompt&&) noexcept;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept;

    PreparedPrompt(const PreparedPrompt&)            = delete;
    PreparedPrompt& operator=(const PreparedPrompt&) = delete;

    [[nodiscard]] PromptSummary summary() const;
    [[nodiscard]] PromptPreparationStats preparation_stats() const noexcept;
    [[nodiscard]] std::span<const TokenId> token_ids() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept;

private:
    explicit PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept;
    std::unique_ptr<PreparedPromptData> data_;

    friend class Frontend;
    friend class PreparedPromptAccess;
};

// Mistral 5 input and output semantics behind the Engine's frontend contract: the tekken
// tokenizer, the chat format v15 (frontend/chat_template.h) and the output channels
// (frontend/output_parser.h). Text only; structured output (grammars) and tool_choice selection
// are rejected with RequestError.
class Frontend {
public:
    Frontend(const Frontend&);
    Frontend& operator=(const Frontend&);
    Frontend(Frontend&&) noexcept;
    Frontend& operator=(Frontend&&) noexcept;
    ~Frontend();

    [[nodiscard]] PreparedPrompt prepare(PromptInput input,
                                         const PreparationControl& control = {}) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input,
                                             const PreparationControl& control = {}) const;
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                bool allow_prefix_identity = true) const;
    // prepare(input) followed by `appended` tokens (the reply so far plus a closing suffix); the
    // output session resumes in the state those tokens leave, e.g. inside the content.
    [[nodiscard]] PreparedPrompt prepare_continuation(PromptInput input,
                                                      std::span<const TokenId> appended,
                                                      const PreparationControl& control = {}) const;
    [[nodiscard]] ReasoningGuardTokens reasoning_guard_tokens() const;
    // Raw text to ids, control-token spellings included ("[INST]" is the control token).
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text) const;
    [[nodiscard]] std::string detokenize_text(std::span<const TokenId> token_ids) const;
    // The tokens the sampler may draw when no character of `scripts` may be written
    // (text/script_mask.h), one bit per token of the public domain. Control tokens stay allowed.
    [[nodiscard]] std::vector<std::uint32_t>
    script_token_mask(std::span<const MaskedScript> scripts) const;
    [[nodiscard]] MediaCacheSummary media_cache_summary() const;
    [[nodiscard]] OutputSession
    make_output_session(const PreparedPrompt& prompt, const StopPolicy& caller_stop,
                        const OutputOptions& output                       = {},
                        const ThinkingControlOptions& thinking            = {},
                        const std::optional<OutputConstraint>& constraint = {},
                        const ToolChoice& tool_choice                     = {}) const;
    [[nodiscard]] const StopPolicy& default_stop_policy() const noexcept;
    [[nodiscard]] const ModelSamplingDefaults& sampling_defaults() const noexcept;

private:
    class Impl;
    explicit Frontend(std::shared_ptr<const Impl> impl) noexcept;
    std::shared_ptr<const Impl> impl_;

    friend Frontend make_frontend(const FrontendResources& resources, FrontendOptions options);
};

[[nodiscard]] Frontend make_frontend(const FrontendResources& resources, FrontendOptions options);

} // namespace ninfer::models::mistral5
