#pragma once

#include "text/byte_span.h"
#include "text/jinja.h"

#include <ninfer/types.h>

#include <ctime>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::glimmer::frontend {

struct RenderedChat {
    std::string text;
    // Client-supplied text (message content, reasoning, tool names and arguments, template
    // parameters): encoded as ordinary text even where it spells an added token.
    std::vector<text::ByteSpan> literal_spans;
};

// The template's name of an effort: low, medium, high and xhigh as they are; none and minimal fold
// to low (Muse Glimmer has no thinking switch), max to xhigh.
[[nodiscard]] std::string_view template_effort_name(ReasoningEffort effort) noexcept;

// The checkpoint's chat_template.jinja, rendered with the engine's Jinja interpreter from the
// public prompt input, with the generation prompt: the rendering starts with <|begin_of_text|>
// and ends with "<|start|>assistant", and the model writes its own " to=RECIPIENT<|message|>".
//
// Input mapping: system, developer, user, assistant and tool messages keep their roles (a leading
// system or developer message becomes the instructions of the system block); one text part
// renders as a string content, several as a list of text parts; media are refused (text only).
// A tool message names its tool through tool_call_id, matched against the calls in the history.
// The reasoning effort is PromptOptions::reasoning_effort (template_effort_name) or a
// "reasoning_effort" string in chat_template_kwargs_json, which the template checks itself;
// enable_thinking=false selects effort low and conflicts with any other. The other template
// parameters (cutoff_date, current_date, deferred_render_mode, response_format) pass through
// chat_template_kwargs_json; current_date defaults to the render time's local date
// (strftime_now). Continuation of a final assistant message is rejected.
class CompiledChatTemplate {
public:
    // `bos_token`: tokenizer_config.json bos_token, the template's bos_token variable.
    [[nodiscard]] static CompiledChatTemplate
    resolve(std::string_view source, std::string bos_token,
            std::string source_name = "chat_template.jinja");
    [[nodiscard]] RenderedChat render(std::span<const ChatMessage> messages,
                                      const PromptOptions& options = {},
                                      std::time_t timestamp        = std::time(nullptr)) const;

private:
    CompiledChatTemplate(text::JinjaTemplate compiled, std::string bos_token)
        : compiled_(std::move(compiled)), bos_token_(std::move(bos_token)) {}

    text::JinjaTemplate compiled_;
    std::string bos_token_;
};

} // namespace ninfer::models::glimmer::frontend
