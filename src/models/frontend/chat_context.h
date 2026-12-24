#pragma once

// The variables a checkpoint's chat template reads, for the templates whose only control of the
// reasoning is reasoning_effort, and the text it renders.

#include "ninfer/types.h"
#include "text/jinja.h"

#include <nlohmann/json.hpp>

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models {

struct RenderedChat {
    std::string text;
    // Client-supplied text (message content, reasoning, tool names and arguments, template
    // parameters): encoded as ordinary text even where it spells an added token.
    std::vector<text::ByteSpan> literal_spans;
};

// The name a template finds for a tool message in the calls of the history, when several of them
// have its tool_call_id.
enum class ToolNameLookup {
    LastCall,  // the last one's; the id itself when no call has it
    EveryCall, // all of them, one after the other; no name when no call has it
};

struct ChatTemplateRules {
    // The model, in the refusal of a continued assistant message.
    std::string_view model;
    // The role a developer message has in the template.
    std::string_view developer_role;
    // The template's name of an effort; empty: refused.
    std::string_view (*effort_name)(ReasoningEffort) noexcept;
    // The template has no thinking switch: thinking off is this effort.
    std::string_view off_effort;
    // The template takes the effort as a number too, where 0 is thinking off.
    bool numeric_effort      = false;
    ToolNameLookup tool_name = ToolNameLookup::LastCall;
    // What else the template refuses of its parameters (std::invalid_argument).
    void (*check_parameters)(const nlohmann::ordered_json& parameters) = nullptr;
};

// chat_template_kwargs, the request's reasoning controls folded into reasoning_effort, the
// messages, the tools and add_generation_prompt. Every tool message carries the name the template
// would find by itself: its search reads the whole history for each of them. std::invalid_argument
// on what the request may not ask: a parameter the server writes, contradicting controls, no
// message, a message to continue.
[[nodiscard]] nlohmann::ordered_json chat_template_context(std::span<const ChatMessage> messages,
                                                           const PromptOptions& options,
                                                           const ChatTemplateRules& rules);

} // namespace ninfer::models
