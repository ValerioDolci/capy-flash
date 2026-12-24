// The name the engine writes on a tool message (models/frontend/chat_context.h) against the search
// of the templates themselves, copied here from the ones of Muse Glimmer 1.5 and Inkling 2 Mini:
// the same history renders the same text and the same client-supplied spans with the name filled in
// and with it taken away. CPU only.

#include "models/frontend/chat_context.h"
#include "text/jinja.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

using ninfer::ChatMessage;
using ninfer::ChatRole;
using ninfer::models::ChatTemplateRules;
using ninfer::models::ToolNameLookup;
using Json = nlohmann::ordered_json;

constexpr const char* kGlimmer = R"({%- for message in messages -%}
{%- if message['role'] == 'tool' -%}
{%- set tname = message.get('name') -%}
{%- if not tname -%}
{%- set tcid = message.get('tool_call_id') -%}
{%- set tns = namespace(name=tcid if tcid else '') -%}
{%- for m in messages -%}{%- if m.get('tool_calls') -%}{%- for tc in m['tool_calls'] -%}
{%- if tcid is not none and tc.id is defined and tc.id == tcid -%}
{%- set tns.name = tc.function.name -%}
{%- endif -%}
{%- endfor -%}{%- endif -%}{%- endfor -%}
{%- set tname = tns.name -%}
{%- endif -%}
{{- '[' ~ tname ~ ']' -}}
{%- endif -%}
{%- endfor -%})";

constexpr const char* kInkling = R"({%- for message in messages -%}
{%- if message.role == "tool" -%}
{%- set header = namespace(text='') -%}
{%- if message.name is defined and message.name -%}
{%- set header.text = header.text ~ message.name -%}
{%- elif message.tool_call_id is defined and message.tool_call_id -%}
{%- for prev in messages -%}{%- if prev.role == "assistant" and prev.tool_calls -%}
{%- for tc in prev.tool_calls -%}
{%- if tc.id is defined and tc.id == message.tool_call_id and tc.function.name is defined -%}
{%- set header.text = header.text ~ tc.function.name -%}
{%- endif -%}
{%- endfor -%}
{%- endif -%}{%- endfor -%}
{%- endif -%}
{{- '[' ~ header.text ~ ']' -}}
{%- endif -%}
{%- endfor -%})";

ChatMessage call(std::vector<ninfer::ToolCall> calls) {
    ChatMessage message;
    message.role       = ChatRole::Assistant;
    message.tool_calls = std::move(calls);
    return message;
}

ChatMessage result(std::string id) {
    ChatMessage message;
    message.role = ChatRole::Tool;
    message.parts.push_back({.text = "ok"});
    message.tool_call_id = std::move(id);
    return message;
}

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAILED: %s\n", what);
        ++failures;
    }
}

void compare(const char* source, ToolNameLookup lookup, const std::string& want,
             const std::vector<ChatMessage>& history, const char* what) {
    const ninfer::text::JinjaTemplate compiled{std::string(source), std::string(what)};
    const ChatTemplateRules rules{.model          = what,
                                  .developer_role = "system",
                                  .effort_name    = ninfer::reasoning_effort_name,
                                  .off_effort     = "none",
                                  .tool_name      = lookup};
    const Json named = ninfer::models::chat_template_context(history, {}, rules);
    Json searched    = named;
    for (Json& message : searched["messages"]) { message.erase("name"); }
    const auto a = compiled.render(named), b = compiled.render(searched);
    check(a.text == b.text, what);
    check(a.text == want, what);
    check(a.literal_spans.size() == b.literal_spans.size(), what);
    for (std::size_t i = 0; i < std::min(a.literal_spans.size(), b.literal_spans.size()); ++i) {
        check(a.literal_spans[i].begin == b.literal_spans[i].begin &&
                  a.literal_spans[i].end == b.literal_spans[i].end,
              what);
    }
}

} // namespace

int main() {
    // An id of one call, an id two calls share (a client that numbers the calls of each turn from
    // zero), a result ahead of the last call with its id, an id no call has, no id.
    const std::vector<ChatMessage> history{
        call({{.id = "0", .name = "read"}, {.id = "1", .name = "list"}}),
        result("0"),
        result("1"),
        call({{.id = "0", .name = "write"}}),
        result("0"),
        result("9"),
    };
    compare(kGlimmer, ToolNameLookup::LastCall, "[write][list][write][9]", history, "last call");
    compare(kInkling, ToolNameLookup::EveryCall, "[readwrite][list][readwrite][]", history,
            "every call");
    if (failures == 0) { std::printf("tool names: as the templates find them\n"); }
    return failures == 0 ? 0 : 1;
}
