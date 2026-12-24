#include "models/inkling2/frontend/frontend.h"

#include "models/frontend/chat_frontend_impl.h"
#include "models/frontend/generation_config.h"
#include "models/inkling2/frontend/chat_template.h"
#include "models/inkling2/frontend/prepared_prompt.h"
#include "models/inkling2/frontend/processor.h"
#include "models/inkling2/frontend/prompt_layout.h"
#include "models/inkling2/frontend/tokenizer.h"
#include "models/inkling2/frontend/turn.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::models::inkling2 {

ModelSamplingDefaults sampling_defaults_from(std::string_view generation_config_json) {
    const SamplingPreset preset =
        sampling_preset_from(generation_config_json, {.top_p = 1.0, .top_k = 0.0});
    return ModelSamplingDefaults{.thinking = preset, .non_thinking = preset};
}

namespace frontend {

// Inkling 2 behind the chat frontend (ChatDialect in models/frontend/chat_frontend_impl.h).
class Dialect {
public:
    using Tokenizer = frontend::Tokenizer;

    static constexpr std::string_view kName = "Inkling 2";
    // The model's own continuation after a thinking message: close it and open a text message.
    static constexpr std::string_view kThinkingControl =
        "<|end_message|><|message_model|><|content_text|>";
    static constexpr std::string_view kThinkingClose = "<|end_message|>";
    static constexpr const char* kThinkingControlError =
        "Inkling 2 tokenizer cannot encode the thinking control as three control tokens";
    static constexpr vision::MediaGeometry kMedia     = kMediaGeometry;
    static constexpr std::uint32_t kDefaultItemTokens = kDefaultMaxVisionTokens;
    static constexpr std::uint32_t kMaximumItemTokens = std::numeric_limits<std::uint32_t>::max();

    static std::shared_ptr<const Tokenizer> load_tokenizer(const FrontendResources& resources) {
        return std::make_shared<const Tokenizer>(
            kTokenizerRules,
            text::TokenizerResources{.tokenizer_json         = resources.tokenizer_json,
                                     .tokenizer_config_json  = resources.tokenizer_config_json,
                                     .generation_config_json = resources.generation_config_json});
    }

    static ModelSamplingDefaults sampling(std::string_view generation_config_json) {
        return sampling_defaults_from(generation_config_json);
    }

    static vision::MediaFamily media_family(std::uint64_t max_tokens) {
        return frontend::media_family(max_tokens);
    }

    // The turn after a chat prompt: thinking messages, then one text message, up to the end of the
    // turn.
    static text::TurnFrame answer_frame() {
        const std::string message = text::control_spelling(0);
        return {.reasoning_open  = message + text::control_spelling(1),
                .reasoning_close = text::control_spelling(3),
                .content_open    = message + text::control_spelling(2),
                .content_close   = text::control_spelling(3)};
    }

    static std::array<TokenId, 4> answer_controls(const Tokenizer& tokenizer) {
        return {tokenizer.added_token_id("<|message_model|>").value(),
                tokenizer.added_token_id("<|content_thinking|>").value(),
                tokenizer.added_token_id("<|content_text|>").value(),
                tokenizer.added_token_id("<|end_message|>").value()};
    }

    Dialect(std::shared_ptr<const Tokenizer> tokenizer, ChatTemplateSource source,
            const FrontendResources& resources, bool vision)
        : tokenizer_(std::move(tokenizer)),
          template_(CompiledChatTemplate::resolve(source.text, std::move(source.name))),
          layout_(layout_tokens(*tokenizer_)) {
        if (!vision) { return; }
        const auto placeholder = tokenizer_->added_token_id(resources.image_token);
        if (!placeholder) {
            throw std::invalid_argument("Inkling 2 tokenizer lacks the image placeholder '" +
                                        std::string(resources.image_token) + "'");
        }
        image_token_ = *placeholder;
    }

    [[nodiscard]] bool is_thinking_control(std::span<const TokenId> ids) const {
        return ids.size() == 3 && std::ranges::all_of(ids, [&](TokenId token) {
                   return tokenizer_->is_special_token(token);
               });
    }

    [[nodiscard]] RenderedChat render(const PromptInput& input) const {
        return template_.render(input.messages, input.options);
    }

    [[nodiscard]] std::vector<TokenId> expand(std::span<const TokenId> ids,
                                              std::span<vision::Item> items) const {
        return vision::expand_images(ids, image_token_, items, kMedia);
    }

    void describe(PreparedPromptData& data, const PromptInput& input) const {
        data.layout = inspect_prompt_layout(data.token_ids, input.messages,
                                            !input.options.tool_jsons.empty(), layout_);
    }

    [[nodiscard]] Turn turn(const PreparedPromptData& data, const StopPolicy&, bool opens_reasoning,
                            bool) const {
        return Turn(*tokenizer_, data.filtered_out_tool_names, opens_reasoning);
    }

private:
    std::shared_ptr<const Tokenizer> tokenizer_;
    CompiledChatTemplate template_;
    LayoutTokens layout_;
    TokenId image_token_ = -1; // with Vision: the image placeholder
};

} // namespace frontend
} // namespace ninfer::models::inkling2

template class ninfer::models::ChatFrontend<ninfer::models::inkling2::PreparedPromptData,
                                            ninfer::models::inkling2::frontend::Turn,
                                            ninfer::models::inkling2::frontend::Dialect>;
