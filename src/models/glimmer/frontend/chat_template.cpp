#include "models/glimmer/frontend/chat_template.h"

#include <array>
#include <string>
#include <utility>

namespace ninfer::models::glimmer::frontend {

std::string_view template_effort_name(ReasoningEffort effort) noexcept {
    switch (effort) {
    case ReasoningEffort::None:
    case ReasoningEffort::Minimal:
    case ReasoningEffort::Low:
        return "low";
    case ReasoningEffort::Medium:
        return "medium";
    case ReasoningEffort::High:
        return "high";
    case ReasoningEffort::XHigh:
    case ReasoningEffort::Max:
        return "xhigh";
    }
    return {};
}

CompiledChatTemplate CompiledChatTemplate::resolve(std::string_view source, std::string bos_token,
                                                   std::string source_name) {
    return CompiledChatTemplate(text::JinjaTemplate(std::string(source), std::move(source_name)),
                                std::move(bos_token));
}

RenderedChat CompiledChatTemplate::render(std::span<const ChatMessage> messages,
                                          const PromptOptions& options,
                                          std::time_t timestamp) const {
    static constexpr ChatTemplateRules kRules{.model          = "Muse Glimmer",
                                              .developer_role = "developer",
                                              .effort_name    = template_effort_name,
                                              .off_effort     = "low"};
    nlohmann::ordered_json context = chat_template_context(messages, options, kRules);
    context.erase("enable_thinking");
    // bos_token is engine-supplied: unlike client values, it encodes as the added token it spells.
    context["bos_token"] = bos_token_;
    static const std::array<std::string, 1> control{"bos_token"};
    text::TemplateOutput output =
        compiled_.render(context, {.timestamp = timestamp, .control_variables = control});
    return RenderedChat{.text          = std::move(output.text),
                        .literal_spans = std::move(output.literal_spans)};
}

} // namespace ninfer::models::glimmer::frontend
