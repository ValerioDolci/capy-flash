#include "models/frontend/chat_context.h"

#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace ninfer::models {
namespace {

using Json = nlohmann::ordered_json;

std::string_view role_name(ChatRole role, const ChatTemplateRules& rules) {
    switch (role) {
    case ChatRole::System:
        return "system";
    case ChatRole::Developer:
        return rules.developer_role;
    case ChatRole::User:
        return "user";
    case ChatRole::Assistant:
        return "assistant";
    case ChatRole::Tool:
        return "tool";
    }
    throw std::invalid_argument("invalid chat role");
}

// The template renders the arguments of a past call from an object (keys in their given order).
Json history_tool_arguments(const ToolCall& call) {
    if (call.arguments_json.empty()) { return Json::object(); }
    Json arguments = Json::parse(call.arguments_json, nullptr, false);
    if (arguments.is_discarded() || !arguments.is_object()) {
        throw std::invalid_argument("tool call '" + call.name +
                                    "' in the history has arguments that are not a JSON object");
    }
    return arguments;
}

Json message_value(const ChatMessage& message, const ChatTemplateRules& rules) {
    Json value{{"role", role_name(message.role, rules)}};
    if (message.parts.size() <= 1 &&
        (message.parts.empty() || message.parts.front().kind == MessagePartKind::Text)) {
        value["content"] = message.parts.empty() ? std::string() : message.parts.front().text;
    } else {
        value["content"] = Json::array();
        for (const MessagePart& part : message.parts) {
            value["content"].push_back(part.kind == MessagePartKind::Media
                                           ? Json{{"type", "image"}}
                                           : Json{{"type", "text"}, {"text", part.text}});
        }
    }
    if (!message.reasoning_content.empty()) {
        value["reasoning_content"] = message.reasoning_content;
    }
    if (!message.tool_calls.empty()) {
        value["tool_calls"] = Json::array();
        for (const ToolCall& call : message.tool_calls) {
            value["tool_calls"].push_back(
                {{"id", call.id},
                 {"type", "function"},
                 {"function", {{"name", call.name}, {"arguments", history_tool_arguments(call)}}}});
        }
    }
    if (!message.tool_call_id.empty()) { value["tool_call_id"] = message.tool_call_id; }
    return value;
}

// The names of the calls of the history by tool_call_id (ToolNameLookup).
using ToolNames = std::unordered_map<std::string_view, std::string>;

ToolNames tool_names(std::span<const ChatMessage> messages, ToolNameLookup lookup) {
    ToolNames names;
    for (const ChatMessage& message : messages) {
        for (const ToolCall& call : message.tool_calls) {
            std::string& name = names[call.id];
            if (lookup == ToolNameLookup::LastCall) { name.clear(); }
            name += call.name;
        }
    }
    return names;
}

void merge_option(Json& context, const std::string& name, const Json& value) {
    if (context.contains(name) && !context[name].is_null() && context[name] != value) {
        throw std::invalid_argument("conflicting chat template parameter: " + name);
    }
    context[name] = value;
}

Json template_parameters(const PromptOptions& options, const ChatTemplateRules& rules) {
    Json context = options.chat_template_kwargs_json.empty()
                       ? Json::object()
                       : Json::parse(options.chat_template_kwargs_json);
    if (!context.is_object()) {
        throw std::invalid_argument("chat_template_kwargs must be an object");
    }
    for (const auto& item : context.items()) {
        const auto& key = item.key();
        if (key == "messages" || key == "tools" || key == "add_generation_prompt" ||
            key == "continue_final_message" || key == "bos_token" || key == "eos_token" ||
            key == "pad_token") {
            throw std::invalid_argument("chat_template_kwargs cannot override " + key);
        }
    }
    for (const char* name : {"enable_thinking", "reasoning_effort"}) {
        if (context.contains(name) && context[name].is_null()) { context.erase(name); }
    }
    if (options.reasoning_effort) {
        const auto name = rules.effort_name(*options.reasoning_effort);
        if (name.empty()) { throw std::invalid_argument("invalid reasoning effort"); }
        merge_option(context, "reasoning_effort", std::string(name));
    }
    if (options.enable_thinking) {
        merge_option(context, "enable_thinking", *options.enable_thinking);
    }
    if (context.contains("enable_thinking")) {
        if (!context["enable_thinking"].is_boolean()) {
            throw std::invalid_argument("enable_thinking must be a boolean");
        }
        if (!context["enable_thinking"].get<bool>()) {
            if (context.contains("reasoning_effort") &&
                context["reasoning_effort"] != std::string(rules.off_effort) &&
                !(rules.numeric_effort && context["reasoning_effort"] == 0)) {
                throw std::invalid_argument("reasoning_effort conflicts with enable_thinking");
            }
            context["reasoning_effort"] = std::string(rules.off_effort);
        }
    }
    if (rules.check_parameters != nullptr) { rules.check_parameters(context); }
    return context;
}

} // namespace

Json chat_template_context(std::span<const ChatMessage> messages, const PromptOptions& options,
                           const ChatTemplateRules& rules) {
    if (messages.empty()) { throw std::invalid_argument("chat requires at least one message"); }
    if (options.continuation == PromptContinuationMode::ContinueFinalAssistant) {
        throw std::invalid_argument("the " + std::string(rules.model) +
                                    " frontend cannot continue a final assistant message");
    }
    Json context                     = template_parameters(options, rules);
    context["add_generation_prompt"] = true;
    context["messages"]              = Json::array();
    const ToolNames names            = tool_names(messages, rules.tool_name);
    for (const ChatMessage& message : messages) {
        Json value = message_value(message, rules);
        if (message.role == ChatRole::Tool && !message.tool_call_id.empty()) {
            const auto found = names.find(message.tool_call_id);
            if (found != names.end()) {
                value["name"] = found->second;
            } else if (rules.tool_name == ToolNameLookup::LastCall) {
                value["name"] = message.tool_call_id;
            }
        }
        context["messages"].push_back(std::move(value));
    }
    if (!options.tool_jsons.empty()) {
        context["tools"] = Json::array();
        for (const std::string& tool : options.tool_jsons) {
            context["tools"].push_back(Json::parse(tool));
        }
    }
    return context;
}

} // namespace ninfer::models
