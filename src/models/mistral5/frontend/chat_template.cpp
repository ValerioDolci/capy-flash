#include "models/mistral5/frontend/chat_template.h"

#include "models/mistral5/frontend/python_json.h"

#include <optional>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace ninfer::models::mistral5::frontend {
namespace {

constexpr std::string_view kMessageSeparator = "\n\n";
// The empty user message mistral_common adds to a request without messages.
constexpr std::size_t kNoInput = std::numeric_limits<std::size_t>::max();

// ReasoningEffort names in increasing effort.
constexpr std::array<std::string_view, 7> kEffortScale = {"none", "minimal", "low", "medium",
                                                          "high", "xhigh",   "max"};

std::optional<std::size_t> effort_rank(std::string_view name) {
    const auto at = std::find(kEffortScale.begin(), kEffortScale.end(), name);
    if (at == kEffortScale.end()) { return std::nullopt; }
    return static_cast<std::size_t>(at - kEffortScale.begin());
}

std::string fold_effort(const ReasoningEffortSettings& settings, std::string_view requested) {
    if (std::find(settings.values.begin(), settings.values.end(), requested) !=
        settings.values.end()) {
        return std::string(requested);
    }
    const std::optional<std::size_t> want = effort_rank(requested);
    if (!want) {
        throw std::invalid_argument("reasoning_effort " + std::string(requested) +
                                    " is not a known effort");
    }
    std::optional<std::size_t> best;
    std::size_t best_distance = std::numeric_limits<std::size_t>::max();
    for (std::size_t index = 0; index < settings.values.size(); ++index) {
        const std::optional<std::size_t> rank = effort_rank(settings.values[index]);
        if (!rank) { continue; }
        const std::size_t distance = *rank > *want ? *rank - *want : *want - *rank;
        const bool higher_tie =
            best && distance == best_distance && *rank > *effort_rank(settings.values[*best]);
        if (distance < best_distance || higher_tie) {
            best          = index;
            best_distance = distance;
        }
    }
    if (!best) { throw std::invalid_argument("the checkpoint accepts no known reasoning effort"); }
    return settings.values[*best];
}

std::string message_text(const ChatMessage& message) {
    std::string text;
    for (const MessagePart& part : message.parts) {
        if (part.kind != MessagePartKind::Text) {
            throw std::invalid_argument("Mistral 5 takes images in user messages only");
        }
        text += part.text;
    }
    return text;
}

ChatRole lowered_role(ChatRole role) {
    return role == ChatRole::Developer ? ChatRole::System : role;
}

struct Chunk {
    bool think = false;
    std::string text;
};

// A user content chunk: text, or the media part `image` (in message and part order).
struct UserChunk {
    std::optional<std::size_t> image;
    std::string text;
};

// One message of the normalized request.
struct Message {
    ChatRole role = ChatRole::User;
    std::string text;
    // Assistant: the content as chunks (reasoning, text); `plain` when it has no reasoning, which
    // mistral_common keeps as a string and right-strips of spaces.
    std::vector<Chunk> chunks;
    bool plain = true;
    std::vector<const ToolCall*> calls;
    std::string tool_call_id;
    // Input messages folded into this one, [first, last].
    std::size_t first_input = 0;
    std::size_t last_input  = 0;
    // A tool result whose group kept its input order: its end is a message boundary.
    bool ordered = true;
    // User: the content as chunks when it has images (text otherwise).
    std::vector<UserChunk> user_chunks;
};

// mistral_common's _aggregate_content_chunks_impl over one role's consecutive messages: text runs
// coalesce (messages joined by "\n\n", parts of one message by nothing), reasoning chunks stay.
void aggregate_assistant(Message& out, std::span<const ChatMessage> group) {
    std::string run;
    bool has_run   = false;
    const auto add = [&](std::string_view text, bool new_message) {
        if (text.empty()) { return; }
        if (has_run && new_message) { run += kMessageSeparator; }
        run += text;
        has_run = true;
    };
    for (const ChatMessage& message : group) {
        const std::string text = message_text(message);
        if (!message.reasoning_content.empty()) {
            out.plain = false;
            if (has_run) { out.chunks.push_back(Chunk{.think = false, .text = std::move(run)}); }
            run.clear();
            has_run = false;
            out.chunks.push_back(Chunk{.think = true, .text = message.reasoning_content});
            add(text, false);
        } else {
            add(text, true);
        }
        for (const ToolCall& call : message.tool_calls) { out.calls.push_back(&call); }
    }
    if (has_run) { out.chunks.push_back(Chunk{.think = false, .text = std::move(run)}); }
}

std::vector<Message> normalize(std::span<const ChatMessage> input) {
    std::vector<Message> out;
    std::size_t images = 0;
    std::vector<std::string> latest_call_ids;
    std::size_t begin = 0;
    while (begin < input.size()) {
        const ChatRole role = lowered_role(input[begin].role);
        std::size_t end     = begin + 1;
        while (end < input.size() && lowered_role(input[end].role) == role) { ++end; }
        const auto group = input.subspan(begin, end - begin);
        switch (role) {
        case ChatRole::User: {
            Message message{.role = role, .first_input = begin, .last_input = end - 1};
            // mistral_common's _aggregate_content_chunks_impl (v15: parts join with nothing,
            // messages with "\n\n"; an image ends the text run).
            std::string run;
            bool has_run   = false;
            bool has_image = false;
            for (const ChatMessage& item : group) {
                bool new_message = has_run;
                for (const MessagePart& part : item.parts) {
                    if (part.kind == MessagePartKind::Media) {
                        if (has_run) {
                            message.user_chunks.push_back(UserChunk{.text = std::move(run)});
                            run.clear();
                            has_run = false;
                        }
                        message.user_chunks.push_back(UserChunk{.image = images++});
                        has_image   = true;
                        new_message = false;
                        continue;
                    }
                    if (part.text.empty()) { continue; }
                    if (has_run && new_message) { run += kMessageSeparator; }
                    run += part.text;
                    has_run     = true;
                    new_message = false;
                }
            }
            if (has_run) { message.user_chunks.push_back(UserChunk{.text = std::move(run)}); }
            if (!has_image) {
                message.text =
                    message.user_chunks.empty() ? std::string() : message.user_chunks.front().text;
                message.user_chunks.clear();
            } else if (message.user_chunks.size() >= 2 && message.user_chunks.back().image &&
                       std::all_of(message.user_chunks.begin(), message.user_chunks.end() - 1,
                                   [](const UserChunk& chunk) { return !chunk.image; })) {
                std::rotate(message.user_chunks.begin(), message.user_chunks.end() - 1,
                            message.user_chunks.end());
            }
            out.push_back(std::move(message));
            break;
        }
        case ChatRole::Assistant: {
            Message message{.role = role, .first_input = begin, .last_input = end - 1};
            aggregate_assistant(message, group);
            for (const ToolCall* call : message.calls) {
                latest_call_ids.push_back(call->id.empty() ? "null" : call->id);
            }
            out.push_back(std::move(message));
            break;
        }
        case ChatRole::System:
            for (std::size_t index = begin; index < end; ++index) {
                out.push_back(Message{.role        = role,
                                      .text        = message_text(input[index]),
                                      .first_input = index,
                                      .last_input  = index});
            }
            break;
        case ChatRole::Tool: {
            std::unordered_map<std::string, std::size_t> call_position;
            for (std::size_t index = 0; index < latest_call_ids.size(); ++index) {
                call_position[latest_call_ids[index]] = index;
            }
            std::unordered_map<std::string, std::size_t> last_result;
            std::vector<Message> results;
            for (std::size_t index = begin; index < end; ++index) {
                last_result[input[index].tool_call_id] = index - begin;
                results.push_back(Message{.role         = role,
                                          .text         = message_text(input[index]),
                                          .tool_call_id = input[index].tool_call_id,
                                          .first_input  = index,
                                          .last_input   = index});
            }
            const auto key = [&](const Message& message) {
                const std::string id = message.tool_call_id.empty() ? "null" : message.tool_call_id;
                const auto at        = call_position.find(id);
                return std::pair<std::size_t, std::size_t>(
                    at == call_position.end() ? std::numeric_limits<std::size_t>::max()
                                              : at->second,
                    last_result.at(message.tool_call_id));
            };
            std::stable_sort(results.begin(), results.end(),
                             [&](const Message& a, const Message& b) { return key(a) < key(b); });
            bool ordered = true;
            for (std::size_t index = 0; index < results.size(); ++index) {
                ordered = ordered && results[index].first_input == begin + index;
            }
            for (Message& message : results) {
                message.ordered = ordered;
                out.push_back(std::move(message));
            }
            latest_call_ids.clear();
            break;
        }
        case ChatRole::Developer:
            break;
        }
        begin = end;
    }
    if (out.empty()) {
        out.push_back(
            Message{.role = ChatRole::User, .first_input = kNoInput, .last_input = kNoInput});
    }
    return out;
}

// json.dumps of the tool definitions as mistral_common's Tool.model_dump writes them.
std::string tools_json(std::span<const std::string> tool_jsons) {
    PyJson list;
    list.kind = PyJson::Kind::Array;
    for (const std::string& source : tool_jsons) {
        const std::optional<PyJson> tool = python_json_loads(source);
        const PyJson* function =
            tool && tool->kind == PyJson::Kind::Object ? tool->find("function") : nullptr;
        const PyJson* name = function != nullptr && function->kind == PyJson::Kind::Object
                                 ? function->find("name")
                                 : nullptr;
        if (name == nullptr || name->kind != PyJson::Kind::String) {
            throw std::invalid_argument(
                "a Mistral 5 tool definition must be a function object with a string name");
        }
        PyJson entry = PyJson::object();
        entry.set("type", PyJson::string("function"));
        PyJson body = PyJson::object();
        body.set("name", *name);
        const PyJson* description = function->find("description");
        if (description != nullptr && description->kind != PyJson::Kind::Null &&
            description->kind != PyJson::Kind::String) {
            throw std::invalid_argument("a Mistral 5 tool description must be a string");
        }
        body.set("description", description != nullptr && description->kind == PyJson::Kind::String
                                    ? *description
                                    : PyJson::string(""));
        const PyJson* parameters = function->find("parameters");
        if (parameters != nullptr && parameters->kind != PyJson::Kind::Null &&
            parameters->kind != PyJson::Kind::Object) {
            throw std::invalid_argument("Mistral 5 tool parameters must be a JSON object");
        }
        body.set("parameters", parameters != nullptr && parameters->kind == PyJson::Kind::Object
                                   ? *parameters
                                   : PyJson::object());
        entry.set("function", std::move(body));
        list.items.push_back(std::move(entry));
    }
    return python_json_dumps(list);
}

// json.dumps of a call's arguments after mistral_common's two JSON passes: the parsed value, "{}"
// for empty arguments, the arguments as a JSON string when they do not parse.
std::string arguments_json(std::string_view arguments) {
    if (arguments.empty()) { return "{}"; }
    if (const std::optional<PyJson> value = python_json_loads(arguments)) {
        return python_json_dumps(*value);
    }
    return python_json_dumps(PyJson::string(std::string(arguments)));
}

std::string rstrip_spaces(std::string text) {
    while (!text.empty() && text.back() == ' ') { text.pop_back(); }
    return text;
}

class IdWriter {
public:
    IdWriter(const Tokenizer& tokenizer, std::size_t max_tokens)
        : tokenizer_(tokenizer), max_tokens_(max_tokens) {}

    void special(int id) {
        if (full()) { return; }
        ids_.push_back(id);
    }

    void text(std::string_view value) {
        if (full()) { return; }
        (void)tokenizer_.append(ids_, value, max_tokens_);
    }

    [[nodiscard]] bool full() const noexcept { return ids_.size() >= max_tokens_; }

    [[nodiscard]] std::uint32_t frontier() const noexcept {
        return static_cast<std::uint32_t>(ids_.size());
    }

    std::vector<int> take() { return std::move(ids_); }

private:
    const Tokenizer& tokenizer_;
    std::size_t max_tokens_;
    std::vector<int> ids_;
};

struct ControlIds {
    explicit ControlIds(const Tokenizer& t)
        : bos(t.bos_id()), eos(t.eos_id()), inst(t.require_special_token("[INST]")),
          inst_end(t.require_special_token("[/INST]")),
          tools(t.require_special_token("[AVAILABLE_TOOLS]")),
          tools_end(t.require_special_token("[/AVAILABLE_TOOLS]")),
          results(t.require_special_token("[TOOL_RESULTS]")),
          results_end(t.require_special_token("[/TOOL_RESULTS]")),
          calls(t.require_special_token("[TOOL_CALLS]")), args(t.require_special_token("[ARGS]")),
          system(t.require_special_token("[SYSTEM_PROMPT]")),
          system_end(t.require_special_token("[/SYSTEM_PROMPT]")),
          think(t.require_special_token("[THINK]")), think_end(t.require_special_token("[/THINK]")),
          settings(t.require_special_token("[MODEL_SETTINGS]")),
          settings_end(t.require_special_token("[/MODEL_SETTINGS]")),
          image(t.special_token_id("[IMG]").value_or(-1)),
          image_break(t.special_token_id("[IMG_BREAK]").value_or(-1)),
          image_end(t.special_token_id("[IMG_END]").value_or(-1)) {}

    int bos, eos, inst, inst_end, tools, tools_end, results, results_end, calls, args, system,
        system_end, think, think_end, settings, settings_end, image, image_break, image_end;
};

} // namespace

std::optional<std::string> resolve_reasoning_effort(const ReasoningEffortSettings& settings,
                                                    const PromptOptions& options) {
    if (settings.values.empty()) { return std::nullopt; }
    std::optional<std::string> requested;
    if (options.reasoning_effort) {
        requested = std::string(reasoning_effort_name(*options.reasoning_effort));
    } else if (!options.chat_template_kwargs_json.empty()) {
        const auto kwargs =
            nlohmann::json::parse(options.chat_template_kwargs_json, nullptr, false);
        if (kwargs.is_discarded() || !kwargs.is_object()) {
            throw std::invalid_argument("chat_template_kwargs must be a JSON object");
        }
        if (kwargs.contains("reasoning_effort") && !kwargs["reasoning_effort"].is_null()) {
            if (!kwargs["reasoning_effort"].is_string()) {
                throw std::invalid_argument(
                    "chat_template_kwargs.reasoning_effort must be a string");
            }
            requested = kwargs["reasoning_effort"].get<std::string>();
        }
    }
    if (!requested && options.enable_thinking == false) { requested = "none"; }
    if (requested) { return fold_effort(settings, *requested); }
    return settings.default_value;
}

PromptContinuationMode resolve_continuation(std::span<const ChatMessage> messages,
                                            PromptContinuationMode requested) {
    return !messages.empty() && messages.back().role == ChatRole::Assistant &&
                   messages.back().tool_calls.empty()
               ? PromptContinuationMode::ContinueFinalAssistant
               : requested;
}

EncodedChat encode_chat(const Tokenizer& tokenizer, std::span<const ChatMessage> messages,
                        const ChatEncodeOptions& options) {
    const ControlIds c(tokenizer);
    const std::vector<Message> normalized = normalize(messages);
    const bool continuation =
        options.continuation == PromptContinuationMode::ContinueFinalAssistant;
    const ChatRole last_role = normalized.back().role;
    if (continuation && last_role != ChatRole::Assistant) {
        throw std::invalid_argument(
            "Cannot continue final message if it is not an assistant message");
    }
    if (!continuation && last_role == ChatRole::Assistant) {
        throw std::invalid_argument("the final message of a new Mistral 5 turn must be a user "
                                    "message or a tool result");
    }
    std::optional<std::size_t> first_user;
    for (std::size_t index = 0; index < normalized.size(); ++index) {
        if (normalized[index].role == ChatRole::User) {
            first_user = index;
            break;
        }
    }

    EncodedChat result;
    result.message_boundaries.assign(messages.size() + 1, std::nullopt);
    result.image_spans.resize(options.images.size());
    IdWriter out(tokenizer, options.max_tokens);
    out.special(c.bos);
    result.message_boundaries[0] = out.frontier();
    for (std::size_t index = 0; index < normalized.size(); ++index) {
        const Message& message = normalized[index];
        switch (message.role) {
        case ChatRole::System:
        case ChatRole::Developer:
            out.special(c.system);
            out.text(message.text);
            out.special(c.system_end);
            break;
        case ChatRole::User:
            if (index == first_user) {
                if (!options.tool_jsons.empty()) {
                    out.special(c.tools);
                    out.text(tools_json(options.tool_jsons));
                    out.special(c.tools_end);
                    result.tools_end = out.frontier();
                }
                if (options.reasoning_effort) {
                    PyJson settings = PyJson::object();
                    settings.set("reasoning_effort", PyJson::string(*options.reasoning_effort));
                    out.special(c.settings);
                    out.text(python_json_dumps(settings));
                    out.special(c.settings_end);
                }
            }
            out.special(c.inst);
            if (message.user_chunks.empty()) {
                out.text(message.text);
            } else {
                for (const UserChunk& chunk : message.user_chunks) {
                    if (!chunk.image) {
                        out.text(chunk.text);
                        continue;
                    }
                    if (*chunk.image >= options.images.size() || c.image < 0 || c.image_break < 0 ||
                        c.image_end < 0) {
                        throw std::invalid_argument("Mistral 5 images need their token grid and "
                                                    "the tokenizer's [IMG] tokens");
                    }
                    const auto [columns, rows] = options.images[*chunk.image];
                    auto& spans                = result.image_spans[*chunk.image];
                    for (std::uint32_t row = 0; row < rows; ++row) {
                        spans.push_back({.begin = out.frontier(), .count = columns});
                        for (std::uint32_t column = 0; column < columns; ++column) {
                            out.special(c.image);
                        }
                        out.special(row + 1 == rows ? c.image_end : c.image_break);
                    }
                }
            }
            out.special(c.inst_end);
            break;
        case ChatRole::Assistant: {
            if (message.chunks.empty() && message.calls.empty()) {
                throw std::invalid_argument(
                    "an assistant message needs text, reasoning or tool calls");
            }
            result.assistant_begins.push_back(out.frontier());
            for (const Chunk& chunk : message.chunks) {
                if (chunk.think) {
                    out.special(c.think);
                    out.text(chunk.text);
                    out.special(c.think_end);
                } else {
                    out.text(message.plain ? rstrip_spaces(chunk.text) : chunk.text);
                }
            }
            for (const ToolCall* call : message.calls) {
                out.special(c.calls);
                out.text(call->name);
                out.special(c.args);
                out.text(arguments_json(call->arguments_json));
            }
            if (!(continuation && index + 1 == normalized.size())) { out.special(c.eos); }
            break;
        }
        case ChatRole::Tool:
            out.special(c.results);
            out.text(message.text);
            out.special(c.results_end);
            break;
        }
        if (message.last_input == kNoInput) { continue; }
        if (message.role != ChatRole::Tool || message.ordered) {
            result.message_boundaries[message.last_input + 1] = out.frontier();
        } else if (index + 1 == normalized.size() || normalized[index + 1].role != ChatRole::Tool) {
            // A reordered group of tool results ends a message boundary only as a whole: after
            // the last of its input messages.
            std::size_t group_last = message.last_input;
            for (std::size_t back = index; back-- > 0 && normalized[back].role == ChatRole::Tool;) {
                group_last = std::max(group_last, normalized[back].last_input);
            }
            result.message_boundaries[group_last + 1] = out.frontier();
        }
    }
    result.truncated = out.full();
    result.ids       = out.take();
    if (result.truncated) {
        // Frontiers past the stop are not frontiers of a complete encoding.
        for (auto& boundary : result.message_boundaries) {
            if (boundary && *boundary >= result.ids.size()) { boundary.reset(); }
        }
    }
    return result;
}

} // namespace ninfer::models::mistral5::frontend
