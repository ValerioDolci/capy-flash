// Mistral 5 frontend against mistral_common and vLLM's MistralParser
// (tests/models/mistral5/tokenizer_fixture.json, written by tools/ref_m5/tokenizer_fixtures.py):
// identical token ids for texts and for v15 conversations, encode/decode round trip, streaming
// decode, the output channels and tool calls of generated turns token by token, the thinking
// budget, the prepared prompt's identity and structured output. Needs tekken.json (and params.json)
// of the checkpoint in NINFER_TEST_MISTRAL5_TOKENIZER_DIR; skips (77) without it. With
// NINFER_TEST_MISTRAL5_TOKENIZER_RANDOM (the --random-out file of the fixture tool) the random
// strings are checked too. CPU only.

#include "models/constrained_output.h"
#include "models/mistral5/frontend/chat_template.h"
#include "models/mistral5/frontend/frontend.h"
#include "models/mistral5/frontend/output_parser.h"
#include "models/mistral5/frontend/prepared_prompt.h"
#include "models/mistral5/frontend/python_json.h"
#include "models/mistral5/frontend/tokenizer.h"
#include "text/utf8_stream.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace m5 = ninfer::models::mistral5;
namespace fe = ninfer::models::mistral5::frontend;
using Json   = nlohmann::ordered_json;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

std::string read_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error("cannot open " + path); }
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

std::string describe(const std::vector<int>& ids) {
    std::string text = "[";
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i != 0) { text += ","; }
        text += std::to_string(ids[i]);
    }
    return text + "]";
}

std::string first_difference(const std::vector<int>& got, const std::vector<int>& want) {
    std::size_t i = 0;
    while (i < got.size() && i < want.size() && got[i] == want[i]) { ++i; }
    const auto window = [&](const std::vector<int>& ids) {
        const std::size_t begin = i < 3 ? 0 : i - 3;
        const std::size_t end   = std::min(ids.size(), i + 5);
        return describe(std::vector<int>(ids.begin() + static_cast<std::ptrdiff_t>(begin),
                                         ids.begin() + static_cast<std::ptrdiff_t>(end)));
    };
    return "first difference at " + std::to_string(i) + " (sizes " + std::to_string(got.size()) +
           "/" + std::to_string(want.size()) + "): got " + window(got) + " want " + window(want);
}

void special_tokens(const fe::Tokenizer& tokenizer, const Json& fixture) {
    const Json& source = fixture.at("source");
    check(tokenizer.vocab_size() == source.at("vocab_size").get<std::size_t>(), "vocab size");
    check(tokenizer.num_special_tokens() == source.at("num_special_tokens").get<std::size_t>(),
          "special token count");
    check(tokenizer.bos_id() == source.at("bos_id").get<int>(), "bos id");
    check(tokenizer.eos_id() == source.at("eos_id").get<int>(), "eos id");
    const std::vector<std::pair<std::string, int>> expected = {{"[INST]", 3},
                                                               {"[/INST]", 4},
                                                               {"[AVAILABLE_TOOLS]", 5},
                                                               {"[/AVAILABLE_TOOLS]", 6},
                                                               {"[TOOL_RESULTS]", 7},
                                                               {"[/TOOL_RESULTS]", 8},
                                                               {"[TOOL_CALLS]", 9},
                                                               {"[SYSTEM_PROMPT]", 17},
                                                               {"[/SYSTEM_PROMPT]", 18},
                                                               {"[ARGS]", 32},
                                                               {"[CALL_ID]", 33},
                                                               {"[THINK]", 34},
                                                               {"[/THINK]", 35},
                                                               {"[MODEL_SETTINGS]", 36},
                                                               {"[/MODEL_SETTINGS]", 37},
                                                               {"<SPECIAL_999>", 999}};
    for (const auto& [spelling, id] : expected) {
        check(tokenizer.special_token_id(spelling) == id, "control token " + spelling);
    }
    check(tokenizer.is_special_token(999) && !tokenizer.is_special_token(1000), "special id range");
    const auto& effort = tokenizer.reasoning_effort();
    check(effort.default_value == "high" && effort.accepts_none &&
              effort.values == std::vector<std::string>{"low", "high", "max"},
          "model_settings_builder.reasoning_effort");
    // Raw text: control-token spellings become control tokens only when asked.
    const std::string text = "a[INST]b</s>";
    const auto parsed      = tokenizer.encode(text, {.parse_special_tokens = true});
    check(std::count(parsed.begin(), parsed.end(), 3) == 1 &&
              std::count(parsed.begin(), parsed.end(), 2) == 1,
          "special parsing finds [INST] and </s>");
    const auto plain = tokenizer.encode(text);
    check(std::none_of(plain.begin(), plain.end(), [](int id) { return id < 1000; }),
          "plain encoding keeps control spellings as text");
    check(tokenizer.decode(parsed) == text && tokenizer.decode(plain) == text,
          "decode keeps control spellings");
}

void stream_round_trip(const fe::Tokenizer& tokenizer, const std::vector<int>& ids,
                       const std::string& text, const std::string& name) {
    ninfer::text::Utf8Stream stream;
    std::string streamed;
    for (const int id : ids) { streamed += stream.push(tokenizer.decode_token_bytes(id)); }
    streamed += stream.finish();
    check(streamed == text, name + ": streaming decode differs");
}

void texts(const fe::Tokenizer& tokenizer, const Json& fixture) {
    std::size_t passed = 0;
    for (const Json& item : fixture.at("texts")) {
        const std::string name = item.at("name").get<std::string>();
        const std::string text = item.at("text").get<std::string>();
        const auto want        = item.at("ids").get<std::vector<int>>();
        const auto got         = tokenizer.encode(text);
        check(got == want, "text " + name + ": " + first_difference(got, want));
        if (item.at("decode_roundtrip").get<bool>()) {
            check(tokenizer.decode(got) == text, "text " + name + ": decode(encode(x)) != x");
            stream_round_trip(tokenizer, got, text, "text " + name);
        }
        if (got == want) { ++passed; }
    }
    std::cout << "texts: " << passed << "/" << fixture.at("texts").size() << " identical\n";
}

void random_texts(const fe::Tokenizer& tokenizer, const std::string& path) {
    const Json random  = Json::parse(read_file(path));
    std::size_t passed = 0;
    std::size_t shown  = 0;
    for (const Json& item : random.at("items")) {
        const std::string text = item.at("text").get<std::string>();
        const auto want        = item.at("ids").get<std::vector<int>>();
        const auto got         = tokenizer.encode(text);
        if (got == want) {
            ++passed;
        } else if (shown++ < 5) {
            check(false, "random text " + Json(text).dump() + ": " + first_difference(got, want));
        }
    }
    const std::size_t total = random.at("items").size();
    check(passed == total, "random texts differ: " + std::to_string(total - passed));
    std::cout << "random texts (seed " << random.at("seed").get<std::int64_t>() << "): " << passed
              << "/" << total << " identical\n";
}

// Informational: encoding speed on the fixture texts repeated to 1 MiB.
void throughput(const fe::Tokenizer& tokenizer, const Json& fixture) {
    std::string corpus;
    while (corpus.size() < (1U << 20U)) {
        for (const Json& item : fixture.at("texts")) {
            corpus += item.at("text").get<std::string>();
        }
    }
    const auto start = std::chrono::steady_clock::now();
    const auto ids   = tokenizer.encode(corpus);
    const double spent =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "encode: " << corpus.size() / 1e6 / spent << " MB/s, " << ids.size() / spent / 1e6
              << " M tokens/s (" << ids.size() << " tokens)\n";
}

std::optional<ninfer::ReasoningEffort> effort_by_name(const std::string& name) {
    using ninfer::ReasoningEffort;
    for (const ReasoningEffort effort :
         {ReasoningEffort::None, ReasoningEffort::Minimal, ReasoningEffort::Low,
          ReasoningEffort::Medium, ReasoningEffort::High, ReasoningEffort::XHigh,
          ReasoningEffort::Max}) {
        if (ninfer::reasoning_effort_name(effort) == name) { return effort; }
    }
    return std::nullopt;
}

ninfer::ChatRole parse_role(const std::string& role) {
    if (role == "system") { return ninfer::ChatRole::System; }
    if (role == "developer") { return ninfer::ChatRole::Developer; }
    if (role == "user") { return ninfer::ChatRole::User; }
    if (role == "assistant") { return ninfer::ChatRole::Assistant; }
    if (role == "tool") { return ninfer::ChatRole::Tool; }
    throw std::invalid_argument("fixture role " + role);
}

// The fixture's OpenAI-format messages as the public prompt input the server builds.
std::vector<ninfer::ChatMessage> prompt_messages(const Json& messages) {
    std::vector<ninfer::ChatMessage> result;
    for (const Json& item : messages) {
        ninfer::ChatMessage message;
        message.role = parse_role(item.at("role").get<std::string>());
        if (item.contains("content") && !item.at("content").is_null()) {
            const Json& content = item.at("content");
            if (content.is_string()) {
                message.parts.push_back({.text = content.get<std::string>()});
            } else {
                for (const Json& part : content) {
                    message.parts.push_back({.text = part.at("text").get<std::string>()});
                }
            }
        }
        message.reasoning_content = item.value("reasoning_content", std::string());
        message.tool_call_id      = item.value("tool_call_id", std::string());
        for (const Json& call : item.value("tool_calls", Json::array())) {
            message.tool_calls.push_back(
                {.id             = call.at("id").get<std::string>(),
                 .name           = call.at("function").at("name").get<std::string>(),
                 .arguments_json = call.at("function").at("arguments").get<std::string>()});
        }
        result.push_back(std::move(message));
    }
    return result;
}

ninfer::PromptOptions prompt_options(const Json& item) {
    ninfer::PromptOptions options;
    for (const Json& tool : item.value("tools", Json::array())) {
        options.tool_jsons.push_back(tool.dump());
    }
    if (item.contains("kwargs")) {
        const Json& kwargs = item.at("kwargs");
        if (kwargs.contains("reasoning_effort")) {
            options.reasoning_effort =
                effort_by_name(kwargs.at("reasoning_effort").get<std::string>());
        }
        if (kwargs.value("continue_final_message", false)) {
            options.continuation = ninfer::PromptContinuationMode::ContinueFinalAssistant;
        }
    }
    return options;
}

fe::EncodedChat encode(const fe::Tokenizer& tokenizer,
                       const std::vector<ninfer::ChatMessage>& messages,
                       const ninfer::PromptOptions& options) {
    return fe::encode_chat(
        tokenizer, messages,
        {.continuation     = options.continuation,
         .reasoning_effort = fe::resolve_reasoning_effort(tokenizer.reasoning_effort(), options),
         .tool_jsons       = options.tool_jsons});
}

void conversations(const fe::Tokenizer& tokenizer, const Json& fixture) {
    std::size_t passed = 0;
    std::size_t total  = 0;
    for (const Json& item : fixture.at("conversations")) {
        const std::string name = item.at("name").get<std::string>();
        const auto messages    = prompt_messages(item.at("messages"));
        const auto options     = prompt_options(item);
        if (item.contains("error")) {
            // mistral_common rejects a system message after an assistant one; the engine encodes
            // it where it stands, as agentic clients send it.
            const bool lenient = name == "system_after_user";
            try {
                (void)encode(tokenizer, messages, options);
                check(lenient, "conversation " + name + ": accepted, the reference raised " +
                                   item.at("error").get<std::string>());
            } catch (const std::invalid_argument&) {
                check(!lenient, "conversation " + name + ": rejected");
            }
            continue;
        }
        ++total;
        const fe::EncodedChat encoded = encode(tokenizer, messages, options);
        const auto want               = item.at("ids").get<std::vector<int>>();
        check(encoded.ids == want,
              "conversation " + name + ": " + first_difference(encoded.ids, want));
        check(tokenizer.decode(encoded.ids) == item.at("text").get<std::string>(),
              "conversation " + name + ": decoded text differs");
        check(encoded.message_boundaries.back() == encoded.ids.size() ||
                  options.continuation == ninfer::PromptContinuationMode::ContinueFinalAssistant,
              "conversation " + name + ": the last message ends the prompt");
        if (encoded.ids == want) { ++passed; }
    }
    std::cout << "conversations: " << passed << "/" << total
              << " identical (efforts low and max derived from high)\n";
}

void normalization() {
    // Effort resolution on the builder of tekken.json.
    ninfer::PromptOptions options;
    options.chat_template_kwargs_json = R"({"reasoning_effort": "max"})";
    ninfer::PromptOptions typed;
    typed.reasoning_effort = ninfer::ReasoningEffort::Max;
    const fe::ReasoningEffortSettings settings{
        .values = {"low", "high", "max"}, .default_value = "high", .accepts_none = true};
    check(fe::resolve_reasoning_effort(settings, options) == "max", "effort through kwargs");
    check(fe::resolve_reasoning_effort(settings, typed) == "max", "typed effort");
    const auto fold = [&](ninfer::ReasoningEffort effort) {
        ninfer::PromptOptions o;
        o.reasoning_effort = effort;
        return fe::resolve_reasoning_effort(settings, o).value_or("?");
    };
    check(fold(ninfer::ReasoningEffort::None) == "low" &&
              fold(ninfer::ReasoningEffort::Minimal) == "low" &&
              fold(ninfer::ReasoningEffort::Medium) == "high" &&
              fold(ninfer::ReasoningEffort::XHigh) == "max",
          "efforts fold onto low, high and max");
    ninfer::PromptOptions off;
    off.enable_thinking = false;
    check(fe::resolve_reasoning_effort(settings, off) == "low", "enable_thinking=false");
    check(fe::resolve_reasoning_effort(settings, {}) == "high", "default effort");
    check(!fe::resolve_reasoning_effort({}, typed), "no builder, no settings");
}

// A final assistant message is continued also without being asked, unless it calls tools.
void final_assistant() {
    using Mode         = ninfer::PromptContinuationMode;
    const auto message = [](ninfer::ChatRole role, std::string text) {
        return ninfer::ChatMessage{.role = role, .parts = {{.text = std::move(text)}}};
    };
    std::vector<ninfer::ChatMessage> messages = {message(ninfer::ChatRole::User, "Hi")};
    check(fe::resolve_continuation(messages, Mode::NewAssistantTurn) == Mode::NewAssistantTurn,
          "a user message starts a new turn");
    messages.push_back(message(ninfer::ChatRole::Assistant, "Summary:"));
    check(fe::resolve_continuation(messages, Mode::NewAssistantTurn) ==
              Mode::ContinueFinalAssistant,
          "a final assistant message is continued");
    messages.back().tool_calls.push_back({.id = "a", .name = "f", .arguments_json = "{}"});
    check(fe::resolve_continuation(messages, Mode::NewAssistantTurn) == Mode::NewAssistantTurn,
          "final tool calls are not continued");
}

void developer_and_media(const fe::Tokenizer& tokenizer) {
    const auto message = [](ninfer::ChatRole role, std::string text) {
        return ninfer::ChatMessage{.role = role, .parts = {{.text = std::move(text)}}};
    };
    const std::vector<ninfer::ChatMessage> as_system = {message(ninfer::ChatRole::System, "Rules."),
                                                        message(ninfer::ChatRole::User, "Hi")};
    const std::vector<ninfer::ChatMessage> as_developer = {
        message(ninfer::ChatRole::Developer, "Rules."), message(ninfer::ChatRole::User, "Hi")};
    check(encode(tokenizer, as_system, {}).ids == encode(tokenizer, as_developer, {}).ids,
          "developer messages are system messages");
    std::vector<ninfer::ChatMessage> media = {message(ninfer::ChatRole::User, "look")};
    media[0].parts.push_back({.kind = ninfer::MessagePartKind::Media});
    bool rejected = false;
    try {
        (void)encode(tokenizer, media, {});
    } catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "media parts are rejected");
    // The empty request: mistral_common adds an empty user message.
    const auto empty = encode(tokenizer, {}, {});
    check(empty.ids.size() > 3 && empty.ids.front() == tokenizer.bos_id() &&
              empty.ids[empty.ids.size() - 2] == 3 && empty.ids.back() == 4,
          "empty request is <s>...[INST][/INST]");
}

void python_json() {
    const std::vector<std::pair<double, std::string>> floats = {
        {0.0, "0.0"},
        {-0.0, "-0.0"},
        {1.0, "1.0"},
        {2.5, "2.5"},
        {1e-7, "1e-07"},
        {0.0001, "0.0001"},
        {0.00001, "1e-05"},
        {1e15, "1000000000000000.0"},
        {1e16, "1e+16"},
        {1.5e300, "1.5e+300"},
        {123456789012345678.0, "1.2345678901234568e+17"},
        {0.1, "0.1"},
        {-3.25e-10, "-3.25e-10"}};
    for (const auto& [value, want] : floats) {
        check(fe::python_float_repr(value) == want,
              "repr(" + want + ") = " + fe::python_float_repr(value));
    }
    const auto round = [](std::string_view text) {
        const auto value = fe::python_json_loads(text);
        return value ? fe::python_json_dumps(*value) : std::string("<error>");
    };
    check(round(R"({"b":1,"a":[1.50,2e2,-0,true,null,"x\u00e8\n"],"b":3})") ==
              R"({"b": 3, "a": [1.5, 200.0, 0, true, null, "xè\n"]})",
          "dumps(loads(x)) keeps first-key order, last value, Python numbers");
    check(round("123456789012345678901234567890") == "123456789012345678901234567890",
          "big integers stay exact");
    check(round("[NaN, Infinity, -Infinity, 1e400]") == "[NaN, Infinity, -Infinity, Infinity]",
          "non-finite floats");
    check(round(" \"\\u0001\\ud83d\\ude00\" ") == "\"\\u0001😀\"", "escapes");
    for (const std::string_view bad :
         {"{", "[1,]", "01", "1.", "\"\x01\"", "{'a':1}", "1 2", "\"\\ud800\""}) {
        check(!fe::python_json_loads(bad), "loads rejects " + std::string(bad));
    }
    const auto prefix = fe::python_json_raw_decode(R"({"a": 1} trailing)");
    check(prefix && prefix->second == 8, "raw_decode stops after the first value");
}

struct Collected {
    std::string reasoning;
    std::string content;
    std::vector<ninfer::GeneratedToolCall> calls;
    ninfer::ToolCallParseDiagnostics diagnostics;
    ninfer::FinishReason finish    = ninfer::FinishReason::None;
    std::uint32_t reasoning_tokens = 0;
};

void collect(Collected& out, const m5::PublishedOutput& published) {
    for (const ninfer::OutputDelta& delta : published) {
        (delta.channel == ninfer::OutputChannel::Reasoning ? out.reasoning : out.content) +=
            delta.text;
    }
}

// Generated tokens through an output session, `round` tokens per preview.
Collected run_session(m5::OutputSession session, const std::vector<int>& ids, std::size_t round,
                      std::uint32_t budget = 1U << 20U) {
    Collected out;
    std::size_t next = 0;
    while (next < ids.size() && out.finish == ninfer::FinishReason::None) {
        const std::size_t count = std::min(round, ids.size() - next);
        const std::vector<ninfer::TokenId> chunk(ids.begin() + static_cast<std::ptrdiff_t>(next),
                                                 ids.begin() +
                                                     static_cast<std::ptrdiff_t>(next + count));
        const auto decision =
            session.preview_model(chunk, budget, ninfer::FinishReason::OutputLimit);
        collect(out, session.commit_preview());
        next += decision.accepted_tokens;
        budget -= decision.accepted_tokens;
        out.finish = decision.finish_reason;
        if (decision.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl) {
            const std::vector<ninfer::TokenId> control(session.pending_control_tokens().begin(),
                                                       session.pending_control_tokens().end());
            (void)session.preview_control(control, budget);
            collect(out, session.commit_preview());
            budget -= static_cast<std::uint32_t>(control.size());
        }
    }
    if (out.finish == ninfer::FinishReason::None) {
        out.finish = session.preview_terminal(ninfer::FinishReason::OutputLimit).finish_reason;
        collect(out, session.commit_preview());
    }
    out.calls            = session.take_tool_calls();
    out.diagnostics      = session.tool_call_parse_diagnostics();
    out.reasoning_tokens = session.reasoning_tokens();
    return out;
}

m5::PreparedPrompt simple_prompt(const m5::Frontend& frontend) {
    ninfer::PromptInput input;
    input.messages.push_back(
        {.role = ninfer::ChatRole::User, .parts = {{.text = "Che tempo fa a Roma?"}}});
    return frontend.prepare(std::move(input));
}

void parser_cases(const m5::Frontend& frontend, const fe::Tokenizer& tokenizer,
                  const Json& fixture) {
    const m5::PreparedPrompt prompt = simple_prompt(frontend);
    std::size_t passed              = 0;
    for (const Json& item : fixture.at("parser")) {
        const std::string name = item.at("name").get<std::string>();
        std::vector<int> ids   = item.at("ids").get<std::vector<int>>();
        ids.push_back(tokenizer.eos_id());
        const std::string want_reasoning =
            item.at("reasoning").is_null() ? "" : item.at("reasoning").get<std::string>();
        const std::string want_content =
            item.at("content").is_null() ? "" : item.at("content").get<std::string>();
        bool ok = true;
        for (const std::size_t round : {std::size_t{1}, std::size_t{3}, ids.size()}) {
            const Collected got = run_session(frontend.make_output_session(prompt, {}), ids, round);
            const std::string label = "parser " + name + " (" + std::to_string(round) + "/round)";
            ok = ok && got.reasoning == want_reasoning && got.content == want_content;
            check(got.finish == ninfer::FinishReason::StopToken, label + ": finish");
            check(got.reasoning == want_reasoning, label + ": reasoning " +
                                                       Json(got.reasoning).dump() + " want " +
                                                       Json(want_reasoning).dump());
            check(got.content == want_content, label + ": content " + Json(got.content).dump() +
                                                   " want " + Json(want_content).dump());
            const Json& calls = item.at("tool_calls");
            ok                = ok && got.calls.size() == calls.size();
            check(got.calls.size() == calls.size(), label + ": tool call count");
            for (std::size_t i = 0; i < std::min(got.calls.size(), calls.size()); ++i) {
                const bool same =
                    got.calls[i].name == calls[i].at("name").get<std::string>() &&
                    got.calls[i].arguments_json == calls[i].at("arguments").get<std::string>();
                ok = ok && same;
                check(same, label + ": call " + std::to_string(i) + " " + got.calls[i].name + " " +
                                got.calls[i].arguments_json);
            }
        }
        if (ok) { ++passed; }
    }
    std::cout << "parser: " << passed << "/" << fixture.at("parser").size()
              << " identical to the reference (1, 3 and all tokens per round)\n";
}

std::vector<int> ids_of(const fe::Tokenizer& tokenizer, std::initializer_list<std::string> pieces) {
    std::vector<int> ids;
    for (const std::string& piece : pieces) {
        if (const auto special = tokenizer.special_token_id(piece)) {
            ids.push_back(*special);
        } else {
            const auto encoded = tokenizer.encode(piece);
            ids.insert(ids.end(), encoded.begin(), encoded.end());
        }
    }
    return ids;
}

void output_contract(const m5::Frontend& frontend, const fe::Tokenizer& tokenizer) {
    const m5::PreparedPrompt prompt = simple_prompt(frontend);
    // A call open when the output is cut is content.
    {
        const auto ids =
            ids_of(tokenizer, {"[TOOL_CALLS]", "get_weather", "[ARGS]", R"({"city": "Ro)"});
        const Collected got = run_session(frontend.make_output_session(prompt, {}), ids, 1);
        check(got.finish == ninfer::FinishReason::OutputLimit && got.calls.empty() &&
                  got.content == R"(get_weather{"city": "Ro)" &&
                  got.diagnostics.fallback_reason ==
                      ninfer::ToolCallParseFallbackReason::MalformedStructure,
              "cut tool call becomes content: " + got.content);
    }
    // Arguments that are not a JSON object, a name outside the charset, a filtered tool.
    {
        const auto ids      = ids_of(tokenizer, {"[TOOL_CALLS]", "get weather", "[ARGS]", "{}",
                                                 "[TOOL_CALLS]", "now", "[ARGS]", "[1, 2]", "</s>"});
        const Collected got = run_session(frontend.make_output_session(prompt, {}), ids, 2);
        check(got.calls.empty() && got.content == "get weather{}now[1, 2]" &&
                  got.diagnostics.fallback_reason ==
                      ninfer::ToolCallParseFallbackReason::InvalidToolName,
              "malformed calls become content: " + got.content);
    }
    {
        ninfer::PromptInput input;
        input.messages.push_back({.role = ninfer::ChatRole::User, .parts = {{.text = "x"}}});
        input.options.filtered_out_tool_names = {"now"};
        const m5::PreparedPrompt filtered     = frontend.prepare(std::move(input));
        const auto ids      = ids_of(tokenizer, {"[TOOL_CALLS]", "now", "[ARGS]", "{}", "</s>"});
        const Collected got = run_session(frontend.make_output_session(filtered, {}), ids, 1);
        check(got.calls.empty() && got.diagnostics.fallback_reason ==
                                       ninfer::ToolCallParseFallbackReason::FilteredTool,
              "filtered tool stays content");
    }
    // A control token of another turn ends the reply.
    {
        const auto ids      = ids_of(tokenizer, {"Done.", "[INST]", "more"});
        const Collected got = run_session(frontend.make_output_session(prompt, {}), ids, 4);
        check(got.finish == ninfer::FinishReason::StopToken && got.content == "Done.",
              "[INST] ends the reply");
    }
    // Stop strings in content and reasoning.
    {
        ninfer::StopPolicy stop;
        stop.strings.push_back({.text = "STOP", .channel = ninfer::OutputChannel::Content});
        const auto ids =
            ids_of(tokenizer, {"[THINK]", "no STOP here", "[/THINK]", "Answer STOP tail"});
        const Collected got = run_session(frontend.make_output_session(prompt, stop), ids, 1);
        check(got.finish == ninfer::FinishReason::StopString && got.content == "Answer " &&
                  got.reasoning == "no STOP here",
              "stop string in content only");
    }
    // Thinking budget: [/THINK] after the budget's model tokens, the reply goes on as content.
    {
        const auto ids =
            ids_of(tokenizer, {"[THINK]", "one two three four five six", "[/THINK]", "ok"});
        ninfer::ThinkingControlOptions thinking;
        thinking.budget           = 3;
        m5::OutputSession session = frontend.make_output_session(prompt, {}, {}, thinking);
        check(session.control_suffix_tokens() == 0, "no control before [THINK]");
        std::vector<int> head = {ids[0], ids[1], ids[2], ids[3], ids[4]};
        const auto decision   = session.preview_model(head, 100, ninfer::FinishReason::OutputLimit);
        check(decision.accepted_tokens == 4 &&
                  decision.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl,
              "budget reached after three reasoning tokens");
        (void)session.commit_preview();
        check(session.pending_control_tokens().size() == 1 &&
                  session.pending_control_tokens()[0] == 35,
              "the control is [/THINK]");
        const std::vector<int> control = {35};
        (void)session.preview_control(control, 96);
        (void)session.commit_preview();
        const auto rest = ids_of(tokenizer, {"ok", "</s>"});
        (void)session.preview_model(rest, 95, ninfer::FinishReason::OutputLimit);
        Collected tail;
        collect(tail, session.commit_preview());
        const auto stats = session.thinking_stats();
        check(stats.applied && stats.injected_tokens == 1 && stats.model_thinking_tokens == 3 &&
                  tail.content == "ok",
              "after the budget the reply is content");
    }
}

void prepared_prompts(const m5::Frontend& frontend, const fe::Tokenizer& tokenizer) {
    // Identity: execution frontiers where every reply starts and at the prompt end, the turn's
    // checkpoint at the prompt end; tools and the leading system message as shared candidates.
    ninfer::PromptInput input;
    input.messages = {
        {.role = ninfer::ChatRole::System, .parts = {{.text = "Rules."}}},
        {.role = ninfer::ChatRole::User, .parts = {{.text = "Weather?"}}},
        {.role              = ninfer::ChatRole::Assistant,
         .reasoning_content = "call it",
         .tool_calls        = {{.id = "a", .name = "now", .arguments_json = "{}"}}},
        {.role = ninfer::ChatRole::Tool, .parts = {{.text = "12:00"}}, .tool_call_id = "a"},
    };
    input.options.tool_jsons = {R"({"type":"function","function":{"name":"now","parameters":{}}})"};
    const ninfer::PromptInput copy     = input;
    const m5::PreparedPrompt prompt    = frontend.prepare(std::move(input));
    const m5::PreparedPromptData& data = m5::PreparedPromptAccess::view(prompt);
    const fe::EncodedChat encoded      = encode(tokenizer, copy.messages, copy.options);
    const auto tokens                  = static_cast<std::uint32_t>(data.token_ids.size());
    check(data.token_ids == encoded.ids, "prepare encodes the chat");
    check(data.identity.reusable && data.identity.rewrite_checkpoint &&
              data.identity.rewrite_checkpoint->kind == m5::RewriteCheckpointKind::TurnClosure &&
              data.identity.rewrite_checkpoint->frontier == tokens,
          "turn checkpoint at the prompt end");
    const auto& frontiers = data.identity.rewrite_execution_frontiers;
    check(std::is_sorted(frontiers.begin(), frontiers.end()) && !frontiers.empty() &&
              frontiers.back() == tokens &&
              std::find(frontiers.begin(), frontiers.end(), encoded.assistant_begins.at(0)) !=
                  frontiers.end(),
          "execution frontiers at the reply starts");
    check(encoded.tools_end &&
              std::any_of(data.context_cache.opportunities.begin(),
                          data.context_cache.opportunities.end(),
                          [&](const auto& o) { return o.frontier == *encoded.tools_end; }),
          "tool block is a shared candidate");
    check(data.token_ids[*encoded.tools_end - 1] == 6, "tools end after [/AVAILABLE_TOOLS]");
    check(data.has_active_tools && !data.starts_in_reasoning, "prompt flags");
    check(!prompt.summary().starts_in_reasoning && prompt.summary().may_reason() &&
              !frontend.prepare_tokens({3, 4}).summary().may_reason(),
          "thinking budgets apply to chat replies alone");
    check(frontend.count_tokens(copy) == tokens, "count_tokens");

    // Context limit.
    {
        m5::Frontend small = m5::make_frontend(
            m5::FrontendResources{
                .tekken_json =
                    read_file(std::string(std::getenv("NINFER_TEST_MISTRAL5_TOKENIZER_DIR")) +
                              "/tekken.json")},
            {.max_context = 16});
        ninfer::PromptInput longer;
        longer.messages.push_back({.role  = ninfer::ChatRole::User,
                                   .parts = {{.text = std::string(400, 'a') + " b c d e f g"}}});
        bool exceeded = false;
        try {
            (void)small.prepare(std::move(longer));
        } catch (const ninfer::RequestError& error) {
            exceeded = error.kind() == ninfer::RequestErrorKind::ContextLengthExceeded;
        }
        check(exceeded, "context length exceeded");
    }
    // Continuation: the appended reply is replayed into the output session.
    {
        ninfer::PromptInput again = copy;
        const auto appended       = ids_of(tokenizer, {"[THINK]", "hmm", "[/THINK]", "Sono le"});
        const m5::PreparedPrompt continued =
            frontend.prepare_continuation(std::move(again), appended);
        const m5::PreparedPromptData& c = m5::PreparedPromptAccess::view(continued);
        const auto* chat = dynamic_cast<const m5::ChatPromptState*>(c.frontend_state.get());
        check(c.continuation && !continued.summary().may_reason() && chat != nullptr &&
                  chat->resume_tokens == appended &&
                  c.token_ids.size() == tokens + appended.size() &&
                  c.context_cache.opportunities.empty(),
              "continuation prompt");
        const Collected got = run_session(frontend.make_output_session(continued, {}),
                                          ids_of(tokenizer, {" dodici.", "</s>"}), 1);
        check(got.content == " dodici." && got.reasoning.empty(),
              "continuation resumes in content");
    }
    // Raw tokens and text.
    const auto raw = frontend.tokenize_text("[INST]ciao[/INST]");
    check(raw.front() == 3 && raw.back() == 4, "tokenize_text parses control tokens");
    check(frontend.detokenize_text(raw) == "[INST]ciao[/INST]", "detokenize_text");
    const auto guard = frontend.reasoning_guard_tokens();
    check(guard.close_suffix == std::vector<ninfer::TokenId>{35} &&
              guard.think_open == std::vector<ninfer::TokenId>{34} &&
              guard.stop_token_ids == std::vector<ninfer::TokenId>{2},
          "reasoning guard tokens");
    const auto sampling = frontend.sampling_defaults();
    check(sampling.thinking.temperature == 1.0F && sampling.thinking.top_p == 1.0F &&
              std::abs(sampling.thinking.min_p - 0.005F) < 1e-9F,
          "recommended sampling");
}

// Structured output (tests/models/constrained_output.h).
void constraints(const m5::Frontend& frontend, const fe::Tokenizer& tokenizer) {
    const auto prompt = [&](bool tools) {
        ninfer::PromptInput input;
        input.messages.push_back({.role = ninfer::ChatRole::User, .parts = {{.text = "Ciao."}}});
        if (tools) {
            input.options.tool_jsons.push_back(
                R"({"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}})");
        }
        return frontend.prepare(input);
    };
    const auto control = [&](const char* text) {
        return std::pair<std::string, ninfer::TokenId>(text, tokenizer.require_special_token(text));
    };
    constrained_output::Suite<m5::Frontend, m5::PreparedPrompt>(
        frontend,
        {.reasoning_open        = "[THINK]",
         .reasoning_close       = "[/THINK]",
         .content_open          = "",
         .content_after         = "",
         .content_close         = "",
         .foreign               = {"[TOOL_CALLS]", "[/THINK]", "x"},
         .marks                 = {control("[THINK]"), control("[/THINK]"), control("[TOOL_CALLS]"),
                                   control("[INST]")},
         .eos                   = tokenizer.require_special_token("</s>"),
         .budget_counts_opening = false},
        tokenizer.vocab_size(), prompt, check)
        .run();
}

} // namespace

int main() {
    const char* directory = std::getenv("NINFER_TEST_MISTRAL5_TOKENIZER_DIR");
    if (directory == nullptr || *directory == '\0') {
        std::cout << "skip: NINFER_TEST_MISTRAL5_TOKENIZER_DIR is not set\n";
        return 77;
    }
    try {
        const std::string dir    = directory;
        const std::string tekken = read_file(dir + "/tekken.json");
        std::string params;
        try {
            params = read_file(dir + "/params.json");
        } catch (const std::runtime_error&) {}
        const auto loading = std::chrono::steady_clock::now();
        const fe::Tokenizer tokenizer(tekken);
        std::cout
            << "tekken.json loaded in "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - loading).count()
            << " s\n";
        const m5::Frontend frontend = m5::make_frontend(
            {.tekken_json = tekken, .params_json = params}, {.max_context = 65'536});
        const Json fixture = Json::parse(read_file(
            std::string(NINFER_SOURCE_DIR) + "/tests/models/mistral5/tokenizer_fixture.json"));
        special_tokens(tokenizer, fixture);
        texts(tokenizer, fixture);
        throughput(tokenizer, fixture);
        if (const char* random = std::getenv("NINFER_TEST_MISTRAL5_TOKENIZER_RANDOM");
            random != nullptr && *random != '\0') {
            random_texts(tokenizer, random);
        }
        conversations(tokenizer, fixture);
        normalization();
        final_assistant();
        developer_and_media(tokenizer);
        python_json();
        parser_cases(frontend, tokenizer, fixture);
        output_contract(frontend, tokenizer);
        prepared_prompts(frontend, tokenizer);
        constraints(frontend, tokenizer);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout
        << "mistral5 frontend: fixture ids of texts and conversations, round trip, streaming "
           "decode, output channels and tool calls, prepared prompts, structured output passed\n";
    return 0;
}
