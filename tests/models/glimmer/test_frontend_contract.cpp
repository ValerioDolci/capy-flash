// Muse Glimmer Frontend behind the Engine contract: prompt preparation (the fixture's ids, the
// reusable-prefix frontiers against re-rendered prefixes, context limit, rejections), and output
// sessions driven by the fixture's generated turns (tests/models/glimmer/frontend_fixture.json,
// tools/ref_gl/frontend_fixtures.py) in engine steps of 1 and 7 tokens against vLLM's
// MuseGlimmerToolParser, stop tokens (<|end_of_text|>, <|eot|>, not <|eom|>), stop strings inside
// a step, the thinking budget and its close, preview/discard/commit, continuation, the reasoning
// guard tokens and the sampling defaults; prompts with images against the reference processor's ids
// (vision_fixture.json, tools/ref_gl/vision_fixture.py), the image refusals and the media budgets;
// structured output.
// Needs the files of a Muse Glimmer checkpoint in NINFER_TEST_GLIMMER_TOKENIZER_DIR; skips (77)
// without them. CPU only. One section runs alone with its name as the first argument (preparation,
// turns, sessions, contract, images, constraints).

#include "models/constrained_output.h"
#include "models/glimmer/frontend/frontend.h"
#include "models/glimmer/frontend/prepared_prompt.h"
#include "models/glimmer/frontend/tokenizer.h"
#include "models/glimmer/vision_fixture.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace gl = ninfer::models::glimmer;
using Json   = nlohmann::ordered_json;
using ninfer::ChatMessage;
using ninfer::ChatRole;
using ninfer::FinishReason;
using ninfer::OutputChannel;
using ninfer::PromptInput;
using ninfer::RequestError;
using ninfer::RequestErrorKind;
using ninfer::TokenId;

constexpr TokenId kEndOfText = 200'001;
constexpr TokenId kEom       = 200'007;
constexpr TokenId kEot       = 200'008;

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

ChatRole parse_role(const std::string& role) {
    if (role == "system") { return ChatRole::System; }
    if (role == "developer") { return ChatRole::Developer; }
    if (role == "user") { return ChatRole::User; }
    if (role == "assistant") { return ChatRole::Assistant; }
    if (role == "tool") { return ChatRole::Tool; }
    throw std::invalid_argument("fixture role " + role);
}

// The fixture conversation as the server's prompt input. Without its own current_date it gets
// the date the reference rendered with (strftime_now at the fixture's timestamp). An image part
// names an image of vision_fixture.json, `images`.
PromptInput prompt_input(const Json& item, std::time_t timestamp,
                         const nlohmann::json* images = nullptr) {
    PromptInput input;
    for (const Json& source : item.at("messages")) {
        ChatMessage message;
        message.role = parse_role(source.at("role").get<std::string>());
        if (source.contains("content")) {
            const Json& content = source.at("content");
            if (content.is_string()) {
                message.parts.push_back({.text = content.get<std::string>()});
            } else {
                for (const Json& part : content) {
                    if (part.value("type", "text") != "image") {
                        message.parts.push_back({.text = part.at("text").get<std::string>()});
                        continue;
                    }
                    message.parts.push_back(
                        {.kind  = ninfer::MessagePartKind::Media,
                         .media = {.bytes = glimmer_vision_fixture::image_bytes(
                                       *images, part.at("name").get<std::string>())}});
                }
            }
        }
        message.reasoning_content = source.value("reasoning_content", std::string());
        message.tool_call_id      = source.value("tool_call_id", std::string());
        for (const Json& call : source.value("tool_calls", Json::array())) {
            message.tool_calls.push_back(
                {.id             = call.at("id").get<std::string>(),
                 .name           = call.at("function").at("name").get<std::string>(),
                 .arguments_json = call.at("function").at("arguments").dump()});
        }
        input.messages.push_back(std::move(message));
    }
    for (const Json& tool : item.value("tools", Json::array())) {
        input.options.tool_jsons.push_back(tool.dump());
    }
    Json kwargs = item.value("kwargs", Json::object());
    if (!kwargs.contains("current_date")) {
        std::tm local{};
        localtime_r(&timestamp, &local);
        char date[16];
        (void)std::strftime(date, sizeof date, "%Y-%m-%d", &local);
        kwargs["current_date"] = date;
    }
    if (item.contains("effort")) { kwargs["reasoning_effort"] = item.at("effort"); }
    input.options.chat_template_kwargs_json = kwargs.dump();
    return input;
}

void preparation(const gl::Frontend& frontend, const Json& fixture,
                 const nlohmann::json* images = nullptr) {
    const auto timestamp  = fixture.value("timestamp", std::time_t{0});
    std::size_t identical = 0;
    std::size_t frontiers = 0;
    for (const Json& item : fixture.at("conversations")) {
        const std::string name = item.at("name").get<std::string>();
        PromptInput input      = prompt_input(item, timestamp, images);
        const auto want        = item.at("ids").get<std::vector<TokenId>>();
        check(frontend.count_tokens(input) == want.size(), name + ": count_tokens");
        const auto prompt = frontend.prepare(input);
        const auto ids = std::vector<TokenId>(prompt.token_ids().begin(), prompt.token_ids().end());
        check(ids == want, name + ": prepared ids differ from the fixture");
        if (ids == want) { ++identical; }
        const auto summary = prompt.summary();
        check(summary.starts_in_reasoning && summary.prompt_tokens == want.size() &&
                  summary.has_media == (images != nullptr),
              name + ": summary");
        // Every frontier is where the prompt of that many messages puts its generation prompt.
        const auto& data      = gl::PreparedPromptAccess::view(prompt);
        const auto generation = frontend.tokenize_text("<|start|>assistant");
        for (std::size_t n = 1; n < input.messages.size(); ++n) {
            const auto frontier = data.layout.message_frontiers.at(n);
            if (!frontier) { continue; }
            PromptInput shorter = input;
            shorter.messages.resize(n);
            std::vector<TokenId> expected(ids.begin(), ids.begin() + *frontier);
            expected.insert(expected.end(), generation.begin(), generation.end());
            const auto shorter_prompt = frontend.prepare(shorter);
            check(std::equal(expected.begin(), expected.end(), shorter_prompt.token_ids().begin(),
                             shorter_prompt.token_ids().end()),
                  name + ": frontier " + std::to_string(n) + " is not the shorter prompt's end");
            ++frontiers;
        }
        check(data.layout.message_frontiers.back() == ids.size() - generation.size(),
              name + ": the last frontier is not before the generation prompt");
        check(data.layout.leading_frontier > 0 && data.layout.leading_frontier < ids.size(),
              name + ": leading frontier");
        check(data.has_active_tools == item.contains("tools"), name + ": active tools");
    }
    std::cout << "preparation: " << identical << "/" << fixture.at("conversations").size()
              << " identical, " << frontiers << " frontiers checked\n";
}

struct Turn {
    std::string reasoning;
    std::string content;
    std::vector<ninfer::GeneratedToolCall> calls;
    ninfer::ToolCallParseDiagnostics diagnostics;
    FinishReason finish  = FinishReason::None;
    std::size_t accepted = 0;
    std::optional<std::string> stop_string;
    ninfer::ThinkingBudgetStats thinking;
    // Reasoning and content published by each step.
    std::vector<std::pair<std::string, std::string>> steps;
};

void collect(Turn& turn, const gl::PublishedOutput& output) {
    std::string reasoning;
    std::string content;
    for (const auto& delta : output) {
        (delta.channel == OutputChannel::Reasoning ? reasoning : content) += delta.text;
    }
    turn.reasoning += reasoning;
    turn.content += content;
    turn.steps.emplace_back(reasoning, content);
}

// Engine-style driving: steps of `step` tokens, the remaining budget shrinking; a thinking control
// span is applied when the session asks for it; preview_terminal when the tokens run out first.
Turn drive(gl::OutputSession& session, const std::vector<TokenId>& tokens, std::uint32_t budget,
           std::size_t step = 1) {
    Turn turn;
    std::uint32_t remaining = budget;
    std::size_t at          = 0;
    while (at < tokens.size() && turn.finish == FinishReason::None) {
        const std::size_t size = std::min({step, tokens.size() - at, std::size_t{remaining}});
        const auto decision =
            session.preview_model(std::span<const TokenId>(tokens.data() + at, size), remaining,
                                  FinishReason::OutputLimit);
        collect(turn, session.commit_preview());
        at += decision.accepted_tokens;
        turn.accepted += decision.accepted_tokens;
        remaining -= decision.accepted_tokens;
        turn.finish = decision.finish_reason;
        if (decision.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl) {
            const auto control = session.pending_control_tokens();
            const std::vector<TokenId> span(control.begin(), control.end());
            const auto applied = session.preview_control(span, remaining);
            collect(turn, session.commit_preview());
            remaining -= applied.accepted_tokens;
        }
    }
    if (turn.finish == FinishReason::None) {
        turn.finish = session.preview_terminal(FinishReason::Cancelled).finish_reason;
        collect(turn, session.commit_preview());
    }
    turn.calls       = session.take_tool_calls();
    turn.diagnostics = session.tool_call_parse_diagnostics();
    turn.stop_string = session.matched_stop_string();
    turn.thinking    = session.thinking_stats();
    return turn;
}

gl::PreparedPrompt tool_prompt(const gl::Frontend& frontend,
                               const std::vector<std::string>& tools) {
    PromptInput input;
    input.messages.push_back({.role = ChatRole::User, .parts = {{.text = "ciao"}}});
    for (const std::string& name : tools) {
        input.options.tool_jsons.push_back(
            Json{{"type", "function"}, {"function", {{"name", name}}}}.dump());
    }
    return frontend.prepare(input);
}

// The fixture's generated turns through sessions, in steps of 1 and 7 tokens: each step publishes
// what vLLM's streaming parser publishes for it, and the turn ends with vLLM's whole-text channels
// and calls.
void turns(const gl::Frontend& frontend, const Json& fixture) {
    std::size_t passed = 0;
    for (const Json& item : fixture.at("outputs")) {
        const std::string name = item.at("name").get<std::string>();
        const auto ids         = item.at("ids").get<std::vector<TokenId>>();
        const bool stop        = item.at("stop").get<bool>();
        const auto prompt = tool_prompt(frontend, item.at("tools").get<std::vector<std::string>>());
        const int before  = failures;
        for (const std::size_t step : {std::size_t{1}, std::size_t{7}}) {
            const std::string label = "turn " + name + " by " + std::to_string(step);
            auto session            = frontend.make_output_session(prompt, {});
            const Turn turn = drive(session, ids, static_cast<std::uint32_t>(ids.size()), step);
            check(turn.finish == (stop ? FinishReason::StopToken : FinishReason::OutputLimit),
                  label + ": finish reason");
            check(turn.accepted == ids.size(), label + ": accepted tokens");
            const Json& steps = item.at("streaming").at(std::to_string(step));
            // The last step also publishes the turn's end; the earlier ones are vLLM's alone.
            for (std::size_t s = 0; s + 1 < turn.steps.size() && s < steps.size(); ++s) {
                check(turn.steps[s].first == steps[s].at("reasoning").get<std::string>() &&
                          turn.steps[s].second == steps[s].at("content").get<std::string>(),
                      label + ": step " + std::to_string(s) + " publishes [" + turn.steps[s].first +
                          "|" + turn.steps[s].second + "]");
            }
            const std::string content = item.at("content").is_null()
                                            ? std::string()
                                            : item.at("content").get<std::string>();
            check(turn.reasoning == item.at("reasoning").get<std::string>(),
                  label + ": reasoning [" + turn.reasoning + "]");
            check(turn.content == content, label + ": content [" + turn.content + "]");
            check(turn.calls.size() == item.at("tool_calls").size(), label + ": call count");
            for (std::size_t c = 0; c < std::min(turn.calls.size(), item.at("tool_calls").size());
                 ++c) {
                const Json& call = item.at("tool_calls").at(c);
                check(turn.calls[c].name == call.at("name").get<std::string>() &&
                          turn.calls[c].arguments_json == call.at("arguments").get<std::string>(),
                      label + ": call " + std::to_string(c));
            }
            check(turn.diagnostics.structured_call_count == turn.calls.size(),
                  label + ": diagnostics call count");
        }
        if (failures == before) { ++passed; }
    }
    std::cout << "turns: " << passed << "/" << fixture.at("outputs").size()
              << " as MuseGlimmerToolParser in steps of 1 and 7 tokens\n";
}

std::vector<TokenId> ids_of(const gl::Frontend& frontend, const std::string& text) {
    return frontend.tokenize_text(text);
}

void sessions(const gl::Frontend& frontend) {
    const auto prompt = tool_prompt(frontend, {"get_weather"});
    const std::string answer =
        " to=self<|message|>Penso a lungo, molto a lungo.<|eom|><|start|>assistant to=user"
        "<|message|>Il numero è 42, davvero.<|eot|>";

    // <|eom|> ends a message, not the turn; <|end_of_text|> and <|eot|> end it.
    {
        auto session    = frontend.make_output_session(prompt, {});
        const Turn turn = drive(session, ids_of(frontend, answer), 1000);
        check(turn.finish == FinishReason::StopToken &&
                  turn.reasoning == "Penso a lungo, molto a lungo." &&
                  turn.content == "Il numero è 42, davvero.",
              "plain turn: " + turn.reasoning + " | " + turn.content);
        check(session.reasoning_tokens() > 0, "reasoning tokens not counted");
    }
    // A stop string inside a step of 7 ends the output at the token that completes it, as steps
    // of one token do.
    {
        const ninfer::StopPolicy stop{
            .strings = {{.text = "42", .channel = OutputChannel::Content}}};
        auto one          = frontend.make_output_session(prompt, stop);
        const Turn single = drive(one, ids_of(frontend, answer), 1000, 1);
        auto seven        = frontend.make_output_session(prompt, stop);
        const Turn wide   = drive(seven, ids_of(frontend, answer), 1000, 7);
        check(single.finish == FinishReason::StopString && single.content == "Il numero è " &&
                  single.stop_string == "42",
              "stop string by 1: [" + single.content + "]");
        check(wide.finish == FinishReason::StopString && wide.content == single.content &&
                  wide.accepted == single.accepted,
              "stop string by 7: [" + wide.content + "] accepted " + std::to_string(wide.accepted) +
                  " vs " + std::to_string(single.accepted));
    }
    // The thinking budget closes the reasoning message with the template's continuation.
    {
        auto session = frontend.make_output_session(prompt, {}, {}, {.budget = 4});
        check(session.control_suffix_tokens() ==
                  frontend.reasoning_guard_tokens().close_suffix.size(),
              "control suffix size");
        auto tokens         = ids_of(frontend, " to=self<|message|>Penso a lungo, molto a lungo");
        const auto reply    = ids_of(frontend, "Ecco.<|eot|>");
        const std::size_t n = tokens.size();
        tokens.insert(tokens.end(), reply.begin(), reply.end());
        // The reply follows the control span: the model's own tokens past the budget are not fed.
        Turn turn;
        std::uint32_t remaining = 1000;
        std::size_t at          = 0;
        bool controlled         = false;
        while (turn.finish == FinishReason::None && at < tokens.size()) {
            if (controlled && at < n) { at = n; }
            const auto decision = session.preview_model(std::span<const TokenId>(&tokens[at], 1),
                                                        remaining, FinishReason::OutputLimit);
            collect(turn, session.commit_preview());
            at += decision.accepted_tokens;
            remaining -= decision.accepted_tokens;
            turn.finish = decision.finish_reason;
            if (decision.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl) {
                const auto control = session.pending_control_tokens();
                const std::vector<TokenId> span(control.begin(), control.end());
                check(span == frontend.reasoning_guard_tokens().close_suffix,
                      "pending control is not the close suffix");
                (void)session.preview_control(span, remaining);
                collect(turn, session.commit_preview());
                remaining -= static_cast<std::uint32_t>(span.size());
                controlled = true;
            }
        }
        const auto stats = session.thinking_stats();
        check(controlled && stats.applied && stats.model_thinking_tokens == 4 &&
                  stats.injected_tokens == frontend.reasoning_guard_tokens().close_suffix.size(),
              "thinking budget not applied at 4 tokens");
        check(turn.content == "Ecco." && turn.finish == FinishReason::StopToken,
              "reply after the budget: [" + turn.content + "]");
        check(!turn.reasoning.empty() && turn.reasoning.find("lungo") == std::string::npos,
              "reasoning past the budget: [" + turn.reasoning + "]");
    }
    // Preview, discard and the same preview again.
    {
        auto session      = frontend.make_output_session(prompt, {});
        const auto tokens = ids_of(frontend, " to=self<|message|>abc def");
        (void)session.preview_model(tokens, 100, FinishReason::OutputLimit);
        session.discard_preview();
        (void)session.preview_model(tokens, 100, FinishReason::OutputLimit);
        std::string text;
        for (const auto& delta : session.commit_preview()) { text += delta.text; }
        check(text == "abc def", "preview after discard: [" + text + "]");
    }
    // Continuation: the appended reply is replayed unpublished, decoding resumes in the answer.
    {
        PromptInput input;
        input.messages.push_back({.role = ChatRole::User, .parts = {{.text = "ciao"}}});
        const auto appended = ids_of(
            frontend, " to=self<|message|>pensato<|eom|><|start|>assistant to=user<|message|>Ci");
        const auto resumed = frontend.prepare_continuation(input, appended);
        check(!resumed.summary().starts_in_reasoning, "continuation starts in reasoning");
        auto session    = frontend.make_output_session(resumed, {});
        const Turn turn = drive(session, ids_of(frontend, "ao!<|eot|>"), 100);
        check(turn.content == "ao!" && turn.reasoning.empty(),
              "continuation: [" + turn.reasoning + "|" + turn.content + "]");
        bool refused = false;
        try {
            (void)frontend.make_output_session(
                frontend.prepare_continuation(input, std::vector<TokenId>{kEot}), {});
        } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "continuation ending the turn accepted");
    }
    // A call to a tool removed for the turn comes back as content.
    {
        PromptInput input;
        input.messages.push_back({.role = ChatRole::User, .parts = {{.text = "meteo?"}}});
        input.options.tool_jsons.push_back(R"({"type":"function","function":{"name":"x"}})");
        input.options.filtered_out_tool_names = {"get_weather"};
        auto session           = frontend.make_output_session(frontend.prepare(input), {});
        const std::string call = "<atem:invoke name=\"get_weather\">\n</atem:invoke>";
        const Turn turn        = drive(
            session,
            ids_of(frontend, "<|start|>assistant to=get_weather<|message|>" + call + "<|eot|>"),
            100);
        check(turn.calls.empty() && turn.content == call &&
                  turn.diagnostics.fallback_reason ==
                      ninfer::ToolCallParseFallbackReason::FilteredTool,
              "filtered call: [" + turn.content + "]");
    }
    // Raw output publishes every token as text.
    {
        auto session = frontend.make_output_session(prompt, {}, {.raw = true});
        const Turn turn =
            drive(session, ids_of(frontend, " to=self<|message|>x<|eom|>y<|eot|>"), 100);
        check(turn.content == " to=self<|message|>x<|eom|>y<|eot|>" && turn.reasoning.empty(),
              "raw output: [" + turn.content + "]");
    }
    std::cout << "sessions: stop tokens, stop strings, thinking budget, preview, continuation, "
                 "filtered calls, raw\n";
}

void contract(const gl::Frontend& frontend) {
    check(frontend.default_stop_policy().token_ids == std::vector<TokenId>{kEndOfText, kEot},
          "default stop policy is not <|end_of_text|>, <|eot|>");
    const auto guard = frontend.reasoning_guard_tokens();
    check(guard.close_suffix ==
                  frontend.tokenize_text("<|eom|><|start|>assistant to=user<|message|>") &&
              guard.close_suffix.front() == kEom &&
              guard.stop_token_ids == std::vector<TokenId>{kEndOfText, kEot} &&
              guard.think_close == std::vector<TokenId>{kEom} && guard.think_open.empty(),
          "reasoning guard tokens");
    const auto& sampling = frontend.sampling_defaults();
    check(sampling.thinking.temperature == 1.0F && sampling.thinking.top_p == 0.95F &&
              sampling.thinking.top_k == 64 && sampling.non_thinking.temperature == 1.0F &&
              sampling.non_thinking.top_p == 0.95F && sampling.non_thinking.top_k == 64 &&
              sampling.top_k_cap == 64,
          "sampling defaults from generation_config.json");
    const auto fallback = gl::sampling_defaults_from("{}");
    check(fallback.thinking.temperature == 1.0F && fallback.thinking.top_p == 0.95F &&
              fallback.thinking.top_k == 64 && fallback.top_k_cap == 64,
          "sampling defaults without generation_config values");
    check(gl::sampling_defaults_from(R"({"do_sample":false})").thinking.temperature == 0.0F,
          "do_sample=false is greedy");
    check(frontend.detokenize_text(frontend.tokenize_text("città 👍")) == "città 👍",
          "text round trip");

    PromptInput input;
    input.messages.push_back({.role = ChatRole::User, .parts = {{.text = "ciao"}}});
    const auto prompt       = frontend.prepare(input);
    const auto expect_error = [&](const std::function<void()>& call, RequestErrorKind kind,
                                  const std::string& what) {
        try {
            call();
            check(false, what + " accepted");
        } catch (const RequestError& error) {
            check(error.kind() == kind, what + ": wrong error kind");
        }
    };
    expect_error(
        [&] {
            (void)frontend.make_output_session(prompt, {}, {}, {}, {},
                                               {.mode = ninfer::ToolChoiceMode::Required});
        },
        RequestErrorKind::InvalidToolConstraint, "tool_choice required");
    std::string many_words;
    for (int i = 0; i < 5000; ++i) { many_words += " w" + std::to_string(i); }
    PromptInput longer;
    longer.messages.push_back({.role = ChatRole::User, .parts = {{.text = many_words}}});
    expect_error([&] { (void)frontend.prepare(longer); }, RequestErrorKind::ContextLengthExceeded,
                 "prompt over max_context");
    const auto refuses = [&](const std::function<void()>& call, const std::string& what) {
        try {
            call();
            check(false, what + " accepted");
        } catch (const std::invalid_argument&) {
        } catch (const std::out_of_range&) {}
    };
    refuses(
        [&] {
            PromptInput image;
            image.messages.push_back(
                {.role = ChatRole::User, .parts = {{.kind = ninfer::MessagePartKind::Media}}});
            (void)frontend.prepare(image);
        },
        "media");
    refuses(
        [&] {
            PromptInput effort                       = input;
            effort.options.chat_template_kwargs_json = R"({"reasoning_effort":"max"})";
            (void)frontend.prepare(effort);
        },
        "effort max in chat_template_kwargs");
    refuses([&] { (void)frontend.prepare_tokens({1, 2, 999'999}); },
            "prepare_tokens with an id outside the vocabulary");
    const auto raw = frontend.prepare_tokens({1, 2, 3}, false);
    check(raw.token_ids().size() == 3 && !gl::PreparedPromptAccess::view(raw).identity.reusable &&
              !raw.summary().starts_in_reasoning,
          "prepare_tokens identity");
    check(!gl::PreparedPrompt() && frontend.media_cache_summary().entries == 0, "empty values");
    // Tool names a call may be mapped back to.
    PromptInput tools        = input;
    tools.options.tool_jsons = {R"({"type":"function","function":{"name":"f"}})",
                                R"({"type":"namespace","name":"ns","tools":[{"name":"g"}]})"};
    check(gl::PreparedPromptAccess::view(frontend.prepare(tools)).tool_names ==
              std::vector<std::string>{"f", "ns.g"},
          "declared tool names");
    std::cout << "contract: stops, guard tokens, sampling defaults, refusals\n";
}

using MakeFrontend = std::function<gl::Frontend(const gl::FrontendOptions&)>;

// Prompts with images: the items' spans between their delimiters and their payloads, then the
// refusals and the media budgets. Their ids and frontiers are preparation()'s.
void images(const MakeFrontend& make) {
    constexpr TokenId kImageStart = 200'080;
    constexpr TokenId kImageEnd   = 200'081;
    constexpr TokenId kPatch      = 200'092;
    const nlohmann::json fixture  = glimmer_vision_fixture::fixture();
    const Json conversations      = Json::parse(fixture.at("conversations").dump());
    const gl::Frontend frontend   = make({.max_context = 4096, .vision_enabled = true});
    preparation(frontend, Json{{"conversations", conversations}}, &fixture);
    for (const Json& item : conversations) {
        const std::string name = item.at("name").get<std::string>();
        const auto prompt      = frontend.prepare(prompt_input(item, 0, &fixture));
        const auto& data       = gl::PreparedPromptAccess::view(prompt);
        const auto& ids        = data.token_ids;
        std::vector<std::string> names;
        for (const Json& message : item.at("messages")) {
            if (!message.at("content").is_array()) { continue; }
            for (const Json& part : message.at("content")) {
                if (part.at("type") == "image") { names.push_back(part.at("name")); }
            }
        }
        check(data.vision_items.size() == names.size() &&
                  data.media_payloads.size() == names.size(),
              name + ": one item and payload per image");
        std::size_t cursor = 0;
        for (std::size_t k = 0; k < names.size() && k < data.vision_items.size(); ++k) {
            const auto& image = data.vision_items[k];
            const auto grid   = glimmer_vision_fixture::image_entry(fixture, names[k])
                                  .at("grid")
                                  .get<std::vector<std::int32_t>>();
            const auto rows    = static_cast<std::size_t>(grid[0]) * grid[1] / 4;
            const auto opening = std::find(ids.begin() + static_cast<std::ptrdiff_t>(cursor),
                                           ids.end(), kImageStart);
            const auto begin   = static_cast<std::size_t>(opening - ids.begin()) + 1;
            check(image.token_spans.size() == 1 && image.token_spans[0].begin == begin &&
                      image.token_spans[0].count == rows && begin + rows < ids.size() &&
                      std::count(ids.begin() + static_cast<std::ptrdiff_t>(begin),
                                 ids.begin() + static_cast<std::ptrdiff_t>(begin + rows),
                                 kPatch) == static_cast<std::ptrdiff_t>(rows) &&
                      ids[begin + rows] == kImageEnd,
                  name + ": span of image " + std::to_string(k));
            check(image.patch_count == 4 * rows &&
                      data.media_payloads[k]->patch_elements == 4 * rows * 1176,
                  name + ": payload of image " + std::to_string(k));
            cursor = begin + rows;
        }
    }

    // count_tokens refuses what preparation refuses, except a prompt over the context.
    const auto refused = [&](const gl::Frontend& with, const PromptInput& input,
                             RequestErrorKind kind, const std::string& text,
                             const std::string& what) {
        for (const bool count : {false, true}) {
            if (count && kind == RequestErrorKind::ContextLengthExceeded) { continue; }
            try {
                if (count) {
                    (void)with.count_tokens(input);
                } else {
                    (void)with.prepare(input);
                }
                check(false, what + " accepted");
            } catch (const RequestError& error) {
                check(error.kind() == kind &&
                          std::string(error.what()).find(text) != std::string::npos,
                      what + ": " + error.what());
            }
        }
    };
    const PromptInput one = prompt_input(conversations.at(0), 0, &fixture); // 16 image tokens
    refused(make({.max_context = 4096, .vision_enabled = true, .max_prompt_vision_tokens = 15}),
            one, RequestErrorKind::MediaBudgetExceeded, "--max-prompt-vision-tokens",
            "16 image tokens over 15");
    const gl::Frontend small_items =
        make({.max_context = 4096, .vision_enabled = true, .max_item_vision_tokens = 9});
    PromptInput oversized = one;
    oversized.messages[0].parts[0].media.image_resize_policy =
        ninfer::ImageResizePolicy::RejectOversized;
    refused(small_items, oversized, RequestErrorKind::InvalidMedia, "--max-vision-tokens",
            "an image over the ceiling with RejectOversized");
    check(small_items.count_tokens(one) + 7 == frontend.count_tokens(one) &&
              small_items.prepare(one).token_ids().size() == small_items.count_tokens(one),
          "Downsize within 9 tokens per image");
    PromptInput video                     = one;
    video.messages[0].parts[0].media.kind = ninfer::MediaKind::Video;
    refused(frontend, video, RequestErrorKind::InvalidMedia, "video", "video");
    // Over the context only once expanded: the text fits, the image's tokens do not.
    refused(make({.max_context = frontend.count_tokens(one) - 1, .vision_enabled = true}), one,
            RequestErrorKind::ContextLengthExceeded, "too long",
            "expanded prompt over the context");
    std::string assistant;
    try {
        PromptInput history      = one;
        history.messages[0].role = ChatRole::Assistant;
        (void)frontend.prepare(history);
    } catch (const std::invalid_argument& error) { assistant = error.what(); }
    check(assistant.find("user and tool") != std::string::npos,
          "an image in an assistant message: " + assistant);
    std::cout << "images: spans, payloads, refusals, budgets\n";
}

// Structured output (tests/models/constrained_output.h).
void constraints(const gl::Frontend& frontend, const gl::frontend::Tokenizer& tokenizer) {
    const auto prompt = [&](bool tools) {
        PromptInput input;
        input.messages.push_back({.role = ChatRole::User, .parts = {{.text = "Una città."}}});
        if (tools) {
            input.options.tool_jsons.push_back(
                R"({"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}})");
        }
        return frontend.prepare(input);
    };
    constrained_output::Suite<gl::Frontend, gl::PreparedPrompt>(
        frontend,
        {.reasoning_open  = " to=self<|message|>",
         .reasoning_again = "<|start|>assistant to=self<|message|>",
         .reasoning_close = "<|eom|>",
         .content_open    = " to=user<|message|>",
         .content_after   = "<|start|>assistant to=user<|message|>",
         .content_close   = "",
         .foreign         = {"<|message|>", " to=lookup<|message|>", "<|eot|>", "{"},
         .marks           = {{"<|start|>", tokenizer.added_token_id("<|start|>").value()},
                             {"<|message|>", tokenizer.added_token_id("<|message|>").value()},
                             {"<|eom|>", kEom},
                             {"<|eot|>", kEot}},
         .opening_as_text = " to=user<|message|>",
         .eos             = kEot},
        tokenizer.vocab_size(), prompt, check)
        .run();
}

} // namespace

int main(int argc, char** argv) {
    const char* directory = std::getenv("NINFER_TEST_GLIMMER_TOKENIZER_DIR");
    if (directory == nullptr || *directory == '\0') {
        std::cout << "skip: NINFER_TEST_GLIMMER_TOKENIZER_DIR is not set\n";
        return 77;
    }
    const std::string only = argc > 1 ? argv[1] : "";
    const auto runs        = [&](const char* section) { return only.empty() || only == section; };
    try {
        const std::string dir                    = directory;
        const std::string tokenizer_json         = read_file(dir + "/tokenizer.json");
        const std::string tokenizer_config_json  = read_file(dir + "/tokenizer_config.json");
        const std::string generation_config_json = read_file(dir + "/generation_config.json");
        const std::string chat_template_jinja    = read_file(dir + "/chat_template.jinja");
        const MakeFrontend make                  = [&](const gl::FrontendOptions& options) {
            return gl::Frontend::load({.tokenizer_json         = tokenizer_json,
                                                        .tokenizer_config_json  = tokenizer_config_json,
                                                        .chat_template_jinja    = chat_template_jinja,
                                                        .generation_config_json = generation_config_json},
                                                       options);
        };
        const gl::Frontend frontend = make({.max_context = 8'192});
        const Json fixture          = Json::parse(read_file(std::string(NINFER_SOURCE_DIR) +
                                                            "/tests/models/glimmer/frontend_fixture.json"));
        if (runs("preparation")) { preparation(frontend, fixture); }
        if (runs("turns")) { turns(frontend, fixture); }
        if (runs("sessions")) { sessions(frontend); }
        if (runs("contract")) { contract(frontend); }
        if (runs("images")) { images(make); }
        if (runs("constraints")) {
            constraints(frontend, gl::frontend::Tokenizer(
                                      gl::frontend::kTokenizerRules,
                                      {.tokenizer_json         = tokenizer_json,
                                       .tokenizer_config_json  = tokenizer_config_json,
                                       .generation_config_json = generation_config_json}));
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "glimmer frontend contract: preparation, turns, sessions, contract, images and "
                 "constraints passed\n";
    return 0;
}
