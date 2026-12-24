#include "models/glimmer/frontend/frontend.h"

#include "models/frontend/chat_frontend_impl.h"
#include "models/frontend/generation_config.h"
#include "models/glimmer/frontend/chat_template.h"
#include "models/glimmer/frontend/prepared_prompt.h"
#include "models/glimmer/frontend/processor.h"
#include "models/glimmer/frontend/prompt_layout.h"
#include "models/glimmer/frontend/tokenizer.h"
#include "models/glimmer/frontend/turn.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::models::glimmer {

ModelSamplingDefaults sampling_defaults_from(std::string_view generation_config_json) {
    const SamplingPreset preset =
        sampling_preset_from(generation_config_json, {.top_p = 0.95, .top_k = 64.0});
    // The Host sampler of the Glimmer program ranks up to 64 candidates exactly (the model card's
    // top_k).
    return ModelSamplingDefaults{.thinking = preset, .non_thinking = preset, .top_k_cap = 64};
}

namespace frontend {
namespace {

// The names a call may carry: each function's name, and "NAMESPACE.FUNCTION" for the functions
// of a namespace tool.
std::vector<std::string> declared_tool_names(const std::vector<std::string>& tool_jsons) {
    std::vector<std::string> names;
    const auto name_of = [](const nlohmann::json& tool) -> std::optional<std::string> {
        const nlohmann::json& function =
            tool.contains("function") && tool["function"].is_object() ? tool["function"] : tool;
        if (function.contains("name") && function["name"].is_string()) {
            return function["name"].get<std::string>();
        }
        return std::nullopt;
    };
    for (const std::string& source : tool_jsons) {
        const auto tool = nlohmann::json::parse(source, nullptr, false);
        if (!tool.is_object()) { continue; }
        if (tool.value("type", std::string()) == "namespace" && tool.contains("tools") &&
            tool["tools"].is_array()) {
            const auto prefix = name_of(tool);
            for (const auto& member : tool["tools"]) {
                const auto name = member.is_object() ? name_of(member) : std::nullopt;
                if (prefix && name) { names.push_back(*prefix + "." + *name); }
            }
            continue;
        }
        if (auto name = name_of(tool)) { names.push_back(std::move(*name)); }
    }
    return names;
}

} // namespace

// Muse Glimmer behind the chat frontend (ChatDialect in models/frontend/chat_frontend_impl.h).
class Dialect {
public:
    using Tokenizer = frontend::Tokenizer;

    static constexpr std::string_view kName = "Muse Glimmer";
    // The template's continuation after a reasoning message: close it and open the answer.
    static constexpr std::string_view kThinkingControl =
        "<|eom|><|start|>assistant to=user<|message|>";
    static constexpr std::string_view kThinkingClose = "<|eom|>";
    static constexpr const char* kThinkingControlError =
        "Muse Glimmer tokenizer cannot encode the reasoning close as "
        "<|eom|><|start|>assistant to=user<|message|>";
    static constexpr vision::MediaGeometry kMedia     = kMediaGeometry;
    static constexpr std::uint32_t kDefaultItemTokens = kDefaultMaxVisionTokens;
    // The model's own processor stops there.
    static constexpr std::uint32_t kMaximumItemTokens = kDefaultMaxVisionTokens;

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
        return frontend::media_family(static_cast<std::uint32_t>(max_tokens));
    }

    // The turn after a chat prompt's "<|start|>assistant": reasoning messages to=self, then the
    // answer to=user, up to the end of the turn.
    static text::TurnFrame answer_frame() {
        const std::string start   = text::control_spelling(0) + "assistant";
        const std::string message = text::control_spelling(1);
        return {.reasoning_open  = start + " to=self" + message,
                .reasoning_close = text::control_spelling(2),
                .content_open    = start + " to=user" + message,
                .opened          = start};
    }

    static std::array<TokenId, 3> answer_controls(const Tokenizer& tokenizer) {
        return {tokenizer.added_token_id("<|start|>").value(),
                tokenizer.added_token_id("<|message|>").value(),
                tokenizer.added_token_id("<|eom|>").value()};
    }

    Dialect(std::shared_ptr<const Tokenizer> tokenizer, ChatTemplateSource source,
            const FrontendResources&, bool vision)
        : tokenizer_(std::move(tokenizer)),
          template_(CompiledChatTemplate::resolve(source.text, tokenizer_->bos_token(),
                                                  std::move(source.name))),
          layout_(layout_tokens(*tokenizer_)) {
        // <|eom|> ends a message, not the turn: it must not stop generation.
        if (std::ranges::find(tokenizer_->default_stop_token_ids(), layout_.eom) !=
            tokenizer_->default_stop_token_ids().end()) {
            throw std::invalid_argument("generation_config.json stops at <|eom|>");
        }
        if (!vision) { return; }
        const auto image_token = [&](std::string_view name) -> TokenId {
            if (const auto id = tokenizer_->added_token_id(name)) { return *id; }
            throw std::invalid_argument("Muse Glimmer tokenizer lacks " + std::string(name));
        };
        image_start_ = image_token("<|image_start|>");
        image_patch_ = image_token("<|patch|>");
        image_end_   = image_token("<|image_end|>");
    }

    [[nodiscard]] bool is_thinking_control(std::span<const TokenId> ids) const {
        return ids.size() >= 3 && ids.front() == layout_.eom && ids[1] == layout_.start &&
               ids.back() == *tokenizer_->added_token_id("<|message|>");
    }

    [[nodiscard]] RenderedChat render(const PromptInput& input) const {
        return template_.render(input.messages, input.options);
    }

    // The merged tokens of an image between its two delimiters.
    [[nodiscard]] std::vector<TokenId> expand(std::span<const TokenId> ids,
                                              std::span<vision::Item> items) const {
        return vision::expand_images(ids, image_patch_, items, kMedia, image_start_, image_end_);
    }

    void describe(PreparedPromptData& data, const PromptInput& input) const {
        data.layout     = inspect_prompt_layout(data.token_ids, input.messages, layout_);
        data.tool_names = declared_tool_names(input.options.tool_jsons);
    }

    [[nodiscard]] Turn turn(const PreparedPromptData& data, const StopPolicy& policy,
                            bool opens_reasoning, bool constrained) const {
        for (const TokenId token : data.resume_tokens) {
            if (std::ranges::find(policy.token_ids, token) != policy.token_ids.end()) {
                throw std::invalid_argument("continuation tokens end the assistant turn");
            }
        }
        return Turn(*tokenizer_, data.tool_names, data.filtered_out_tool_names, opens_reasoning,
                    constrained);
    }

private:
    std::shared_ptr<const Tokenizer> tokenizer_;
    CompiledChatTemplate template_;
    LayoutTokens layout_;
    // With Vision: the ids of an image's rows.
    TokenId image_start_ = -1;
    TokenId image_patch_ = -1;
    TokenId image_end_   = -1;
};

} // namespace frontend
} // namespace ninfer::models::glimmer

template class ninfer::models::ChatFrontend<ninfer::models::glimmer::PreparedPromptData,
                                            ninfer::models::glimmer::frontend::Turn,
                                            ninfer::models::glimmer::frontend::Dialect>;
