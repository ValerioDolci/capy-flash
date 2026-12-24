#include "models/inkling2/frontend/chat_template.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::inkling2::frontend {
namespace {

using Json = nlohmann::ordered_json;

// The template takes an effort's name or its number.
void check_effort(const Json& parameters) {
    if (parameters.contains("reasoning_effort")) {
        const Json& effort = parameters["reasoning_effort"];
        if (effort.is_string()) {
            const auto name = effort.get<std::string>();
            if (name != "none" && name != "minimal" && name != "low" && name != "medium" &&
                name != "high" && name != "xhigh" && name != "max") {
                throw std::invalid_argument("invalid reasoning_effort template parameter");
            }
        } else if (!effort.is_number() || effort.get<double>() < 0.0 ||
                   effort.get<double>() > 0.99) {
            throw std::invalid_argument("reasoning_effort must be an effort name or a number in "
                                        "[0, 0.99]");
        }
    }
}

} // namespace

CompiledChatTemplate CompiledChatTemplate::resolve(std::string_view source,
                                                   std::string source_name) {
    return CompiledChatTemplate(text::JinjaTemplate(std::string(source), std::move(source_name)));
}

RenderedChat CompiledChatTemplate::render(std::span<const ChatMessage> messages,
                                          const PromptOptions& options) const {
    static constexpr ChatTemplateRules kRules{.model            = "Inkling 2",
                                              .developer_role   = "system",
                                              .effort_name      = reasoning_effort_name,
                                              .off_effort       = "none",
                                              .numeric_effort   = true,
                                              .tool_name        = ToolNameLookup::EveryCall,
                                              .check_parameters = check_effort};
    text::TemplateOutput output =
        compiled_.render(chat_template_context(messages, options, kRules));
    return RenderedChat{.text          = std::move(output.text),
                        .literal_spans = std::move(output.literal_spans)};
}

} // namespace ninfer::models::inkling2::frontend
