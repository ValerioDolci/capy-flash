#pragma once

#include "models/frontend/chat_prompt.h"
#include "models/frontend/output_session.h"
#include "models/output_constraint.h"
#include "ninfer/types.h"
#include "runtime/contract/request.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models {

// The Text component's frontend files (Model::resources() of the artifact); the views must stay
// valid while the frontend is made.
struct ChatFrontendResources {
    std::string_view tokenizer_json;
    std::string_view tokenizer_config_json;
    std::string_view chat_template_jinja;
    std::string_view generation_config_json;
    // The placeholder of an image in the rendered chat, for a family whose image processor names it
    // (processor_config.json image_token); read with ChatFrontendOptions::vision_enabled only.
    std::string_view image_token = {};
};

struct ChatFrontendOptions {
    // Replaces the artifact's chat template when set.
    std::filesystem::path chat_template_path = {};
    std::uint32_t max_context                = 2'048;
    // Images; without Vision a prompt with media is refused.
    bool vision_enabled                    = false;
    std::size_t media_cache_bytes          = kDefaultMediaCacheBytes;
    std::size_t media_live_bytes           = kDefaultMediaLiveBytes;
    std::uint32_t media_preprocess_threads = 0;
    // Merged-token ceiling of one image: a larger one is resized to fit, or refused when the client
    // asks so (ImageResizePolicy::RejectOversized). Without a value, the family's own.
    std::optional<std::uint32_t> max_item_vision_tokens = {};
    // Merged-token ceiling of all images of one prompt, capped at max_context. The prepared patches
    // of one prompt at the ceiling must fit media_live_bytes.
    std::uint32_t max_prompt_vision_tokens = kDefaultMaxPromptVisionTokens;
    // Structured output (models/output_constraint.h).
    OutputConstraintLimits constraint_limits = {};
};

[[nodiscard]] ChatFrontendOptions chat_frontend_options(const EngineOptions& options);

// The chat template's source and its name in the errors: the checkpoint's or --chat-template's.
struct ChatTemplateSource {
    std::string text;
    std::string name;
};

// std::invalid_argument when the replacement cannot be read.
[[nodiscard]] ChatTemplateSource chat_template_source(const ChatFrontendResources& resources,
                                                      const ChatFrontendOptions& options);

// The Engine's frontend contract for the families whose prompt is the checkpoint's own chat
// template rendered by the server's Jinja engine, tokenized, with each image placeholder replaced
// by the rows of its image, and whose model reasons in every turn. tool_choice selection is refused
// with RequestError. What is the family's own:
//   Data     its prepared prompt (chat_prompt.h)
//   Turn     how its tokens read (output_session.h)
//   Dialect  its tokenizer, template and image tokens (ChatDialect in chat_frontend_impl.h)
// The family's frontend.cpp defines the Dialect and instantiates the frontend.
template <class Data, class Turn, class Dialect>
class ChatFrontend {
public:
    using Prompt  = ChatPrompt<Data>;
    using Session = OutputSession<Turn>;

    [[nodiscard]] static ChatFrontend load(const ChatFrontendResources& resources,
                                           const ChatFrontendOptions& options);

    ChatFrontend(const ChatFrontend&);
    ChatFrontend& operator=(const ChatFrontend&);
    ChatFrontend(ChatFrontend&&) noexcept;
    ChatFrontend& operator=(ChatFrontend&&) noexcept;
    ~ChatFrontend();

    [[nodiscard]] Prompt prepare(PromptInput input, const PreparationControl& control = {}) const;
    [[nodiscard]] std::uint32_t count_tokens(PromptInput input,
                                             const PreparationControl& control = {}) const;
    [[nodiscard]] Prompt prepare_tokens(std::vector<TokenId> token_ids,
                                        bool allow_prefix_identity = true) const;
    // prepare(input) followed by `appended` tokens (the reply so far plus a closing suffix); the
    // output session resumes in the state those tokens leave, e.g. inside the answer message.
    [[nodiscard]] Prompt prepare_continuation(PromptInput input, std::span<const TokenId> appended,
                                              const PreparationControl& control = {}) const;
    [[nodiscard]] ReasoningGuardTokens reasoning_guard_tokens() const;
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text) const;
    [[nodiscard]] std::string detokenize_text(std::span<const TokenId> token_ids) const;
    [[nodiscard]] MediaCacheSummary media_cache_summary() const;
    [[nodiscard]] Session
    make_output_session(const Prompt& prompt, const StopPolicy& caller_stop,
                        const OutputOptions& output                       = {},
                        const ThinkingControlOptions& thinking            = {},
                        const std::optional<OutputConstraint>& constraint = {},
                        const ToolChoice& tool_choice                     = {}) const;
    [[nodiscard]] const StopPolicy& default_stop_policy() const noexcept;
    [[nodiscard]] const ModelSamplingDefaults& sampling_defaults() const noexcept;

private:
    class Impl;
    explicit ChatFrontend(std::shared_ptr<const Impl> impl) noexcept;
    std::shared_ptr<const Impl> impl_;
};

} // namespace ninfer::models
