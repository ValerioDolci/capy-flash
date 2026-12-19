// Muse Glimmer frontend against the references (tests/models/glimmer/frontend_fixture.json, written
// by tools/ref_gl/frontend_fixtures.py): identical token ids for texts (and for the random strings
// of NINFER_TEST_GLIMMER_TOKENIZER_RANDOM, the tool's --random-out file, when set), the chat
// template's bytes and ids for conversations with the time fixed, the template's own refusal of
// an effort, and vLLM's MuseGlimmerToolParser on generated turns: the segmented messages, the
// channels and tool calls of the whole text, and what each step publishes when the text arrives 1
// and 7 tokens at a time. Needs the tokenizer files of a Muse Glimmer checkpoint (tokenizer.json,
// tokenizer_config.json, generation_config.json, chat_template.jinja) in
// NINFER_TEST_GLIMMER_TOKENIZER_DIR; skips (77) without them. CPU only. One section runs alone
// with its name as the first argument (texts, random, conversations, rejections, outputs).

#include "models/glimmer/frontend/chat_template.h"
#include "models/glimmer/frontend/output_parser.h"
#include "models/glimmer/frontend/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace gl = ninfer::models::glimmer::frontend;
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

std::string first_text_difference(const std::string& got, const std::string& want) {
    std::size_t i = 0;
    while (i < got.size() && i < want.size() && got[i] == want[i]) { ++i; }
    const std::size_t begin = i < 40 ? 0 : i - 40;
    return "byte " + std::to_string(i) + " (sizes " + std::to_string(got.size()) + "/" +
           std::to_string(want.size()) + "): got [" + got.substr(begin, 80) + "] want [" +
           want.substr(begin, 80) + "]";
}

void special_tokens(const gl::Tokenizer& tokenizer) {
    check(tokenizer.vocab_size() == 202'048, "vocab size is not 202048");
    check(tokenizer.has_exact_token_domain(202'048), "token domain has holes");
    check(tokenizer.default_stop_token_ids() == std::vector<int>{200'001, 200'008},
          "default stops are not <|end_of_text|> and <|eot|>");
    check(tokenizer.bos_token() == "<|begin_of_text|>" && tokenizer.bos_token_id() == 200'000,
          "bos token");
    check(tokenizer.added_token_id("<|eom|>") == 200'007 &&
              tokenizer.added_token_id("<|eot|>") == 200'008 &&
              tokenizer.added_token_id("<|start|>") == 200'022 &&
              tokenizer.added_token_id("<|message|>") == 200'023 &&
              tokenizer.added_token_id("<|finetune_right_pad|>") == 200'018,
          "control token ids");
    check(tokenizer.is_special_token(200'007) && !tokenizer.is_special_token(1000),
          "special token flags");
    // The bos is never added: the template writes it.
    check(tokenizer.encode("ciao").front() != 200'000, "encode added the bos");
    // Literal spans: the same bytes as ordinary text, encoded together with their neighbours.
    const std::string text = "a <|eot|> b";
    const std::vector<ninfer::text::ByteSpan> literal{{.begin = 0, .end = text.size()}};
    check(tokenizer.encode(text, {}, literal) ==
              tokenizer.encode(text, {.parse_added_tokens = false}),
          "literal span is not ordinary text");
    check(tokenizer.encode(text).size() == 4,
          "added token not split out: " + describe(tokenizer.encode(text)));
    check(tokenizer.decode(tokenizer.encode(text), {.skip_special_tokens = true}) == "a  b",
          "skip_special_tokens");
}

void texts(const gl::Tokenizer& tokenizer, const Json& fixture) {
    std::size_t passed = 0;
    for (const Json& item : fixture.at("texts")) {
        const std::string name = item.at("name").get<std::string>();
        const std::string text = item.at("text").get<std::string>();
        const auto want        = item.at("ids").get<std::vector<int>>();
        const auto got         = tokenizer.encode(text);
        check(got == want, "text " + name + ": " + first_difference(got, want));
        check(tokenizer.decode(got) == text, "text " + name + ": decode(encode(x)) != x");
        gl::TokenStreamDecoder stream(tokenizer);
        std::string streamed;
        for (const int id : got) { streamed += stream.push(id); }
        streamed += stream.finish();
        check(streamed == text, "text " + name + ": streaming decode differs");
        if (got == want) { ++passed; }
    }
    std::cout << "texts: " << passed << "/" << fixture.at("texts").size() << " identical\n";
}

void random_texts(const gl::Tokenizer& tokenizer, const std::string& path) {
    const Json items  = Json::parse(read_file(path));
    std::size_t same  = 0;
    std::size_t round = 0;
    for (std::size_t index = 0; index < items.size(); ++index) {
        const std::string text = items[index].at("text").get<std::string>();
        const auto want        = items[index].at("ids").get<std::vector<int>>();
        const auto got         = tokenizer.encode(text);
        if (got == want) {
            ++same;
        } else if (same + 20 > index) {
            check(false, "random " + std::to_string(index) + ": " + first_difference(got, want));
        }
        if (tokenizer.decode(got) == text) { ++round; }
    }
    check(same == items.size(), "random strings with different ids");
    check(round == items.size(), "random strings whose decode differs");
    std::cout << "random: " << same << "/" << items.size() << " identical ids, " << round << "/"
              << items.size() << " round trips\n";
}

ninfer::ChatRole parse_role(const std::string& role) {
    if (role == "system") { return ninfer::ChatRole::System; }
    if (role == "developer") { return ninfer::ChatRole::Developer; }
    if (role == "user") { return ninfer::ChatRole::User; }
    if (role == "assistant") { return ninfer::ChatRole::Assistant; }
    if (role == "tool") { return ninfer::ChatRole::Tool; }
    throw std::invalid_argument("fixture role " + role);
}

ninfer::ReasoningEffort effort_by_name(const std::string& name) {
    using ninfer::ReasoningEffort;
    for (const ReasoningEffort effort : {ReasoningEffort::Low, ReasoningEffort::Medium,
                                         ReasoningEffort::High, ReasoningEffort::XHigh}) {
        if (ninfer::reasoning_effort_name(effort) == name) { return effort; }
    }
    throw std::invalid_argument("fixture effort " + name);
}

// The fixture's OpenAI-style messages as the public prompt input the server builds.
std::vector<ninfer::ChatMessage> prompt_messages(const Json& messages) {
    std::vector<ninfer::ChatMessage> result;
    for (const Json& item : messages) {
        ninfer::ChatMessage message;
        message.role = parse_role(item.at("role").get<std::string>());
        if (item.contains("content")) {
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
                 .arguments_json = call.at("function").at("arguments").dump()});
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
    if (item.contains("effort")) {
        options.reasoning_effort = effort_by_name(item.at("effort").get<std::string>());
    }
    if (item.contains("kwargs")) { options.chat_template_kwargs_json = item.at("kwargs").dump(); }
    return options;
}

void conversations(const gl::Tokenizer& tokenizer, const gl::CompiledChatTemplate& chat,
                   const Json& fixture) {
    const auto timestamp = fixture.at("timestamp").get<std::time_t>();
    std::size_t passed   = 0;
    for (const Json& item : fixture.at("conversations")) {
        const std::string name           = item.at("name").get<std::string>();
        const auto messages              = prompt_messages(item.at("messages"));
        const ninfer::PromptOptions opts = prompt_options(item);
        const gl::RenderedChat rendered  = chat.render(messages, opts, timestamp);
        const std::string want_text      = item.at("text").get<std::string>();
        check(rendered.text == want_text, "conversation " + name + ": rendered text differs at " +
                                              first_text_difference(rendered.text, want_text));
        const auto got  = tokenizer.encode(rendered.text, {}, rendered.literal_spans);
        const auto want = item.at("ids").get<std::vector<int>>();
        check(got == want, "conversation " + name + ": " + first_difference(got, want));
        if (item.contains("effort")) {
            // The same name through chat_template_kwargs.
            ninfer::PromptOptions nested = opts;
            nested.reasoning_effort.reset();
            Json kwargs                      = item.value("kwargs", Json::object());
            kwargs["reasoning_effort"]       = item.at("effort");
            nested.chat_template_kwargs_json = kwargs.dump();
            check(chat.render(messages, nested, timestamp).text == rendered.text,
                  "conversation " + name + ": effort through kwargs differs");
        }
        if (got == want && rendered.text == want_text) { ++passed; }
    }
    std::cout << "conversations: " << passed << "/" << fixture.at("conversations").size()
              << " identical\n";
}

void rejections(const gl::CompiledChatTemplate& chat, const Json& fixture) {
    const std::vector<ninfer::ChatMessage> user{
        {.role = ninfer::ChatRole::User, .parts = {{.text = "hi"}}}};
    const auto error_of = [&](const std::vector<ninfer::ChatMessage>& messages,
                              const ninfer::PromptOptions& options) -> std::optional<std::string> {
        try {
            (void)chat.render(messages, options);
        } catch (const std::exception& error) { return std::string(error.what()); }
        return std::nullopt;
    };
    for (const Json& item : fixture.at("rejections")) {
        const std::string effort  = item.at("effort").get<std::string>();
        const std::string message = item.at("message").get<std::string>();
        const auto error          = error_of(
            user, {.chat_template_kwargs_json = Json{{"reasoning_effort", effort}}.dump()});
        check(error && error->find(message) != std::string::npos,
              "effort " + effort +
                  " is not refused with the template's message: " + error.value_or("accepted"));
    }
    check(error_of(user, {.chat_template_kwargs_json = R"({"reasoning_effort":0.5})"}).has_value(),
          "numeric effort accepted");
    check(error_of({}, {}).has_value(), "no messages accepted");
    check(error_of(user,
                   {.enable_thinking = false, .reasoning_effort = ninfer::ReasoningEffort::High})
              .has_value(),
          "thinking off with high effort accepted");
    check(error_of(user, {.continuation = ninfer::PromptContinuationMode::ContinueFinalAssistant})
              .has_value(),
          "continuation accepted");
    check(error_of({{.role  = ninfer::ChatRole::User,
                     .parts = {{.kind = ninfer::MessagePartKind::Media}}}},
                   {})
              .has_value(),
          "media accepted");
    check(error_of(user, {.chat_template_kwargs_json = R"({"bos_token":"x"})"}).has_value(),
          "bos_token override accepted");
    // Thinking off is the lowest effort; every typed effort folds onto the template's four.
    const auto render = [&](const ninfer::PromptOptions& options) {
        return chat.render(user, options, 1'797'681'600).text;
    };
    const std::string low = render({.reasoning_effort = ninfer::ReasoningEffort::Low});
    check(low.find("Reasoning strength: 8.") != std::string::npos, "low is not strength 8");
    check(render({.enable_thinking = false}) == low, "enable_thinking=false is not effort low");
    check(render({.enable_thinking = false, .reasoning_effort = ninfer::ReasoningEffort::Low}) ==
              low,
          "enable_thinking=false with effort low");
    check(render({.reasoning_effort = ninfer::ReasoningEffort::None}) == low, "none is not low");
    check(render({.reasoning_effort = ninfer::ReasoningEffort::Minimal}) == low,
          "minimal is not low");
    check(render({.reasoning_effort = ninfer::ReasoningEffort::Max}) ==
              render({.reasoning_effort = ninfer::ReasoningEffort::XHigh}),
          "max is not xhigh");
    check(render({}) == render({.reasoning_effort = ninfer::ReasoningEffort::XHigh}),
          "the default effort is not xhigh");
    check(render({}).find("Current date: 2026-12-19.") != std::string::npos,
          "current_date does not come from the render time");
}

// The text the parser sees for `ids`, one piece per token (complete UTF-8 as it arrives).
std::vector<std::string> token_texts(const gl::Tokenizer& tokenizer, const std::vector<int>& ids) {
    gl::TokenStreamDecoder decoder(tokenizer);
    std::vector<std::string> pieces;
    for (const int id : ids) { pieces.push_back(decoder.push(id)); }
    if (!pieces.empty()) { pieces.back() += decoder.finish(); }
    return pieces;
}

std::string arguments_of(const Json& call) { return call.at("arguments").get<std::string>(); }

void outputs(const gl::Tokenizer& tokenizer, const Json& fixture) {
    std::size_t passed = 0;
    for (const Json& item : fixture.at("outputs")) {
        const std::string name = item.at("name").get<std::string>();
        auto ids               = item.at("ids").get<std::vector<int>>();
        check(tokenizer.encode(item.at("text").get<std::string>()) == ids,
              "output " + name + ": ids");
        if (item.at("stop").get<bool>()) { ids.pop_back(); }
        const std::vector<std::string> pieces = token_texts(tokenizer, ids);
        const auto tools                      = item.at("tools").get<std::vector<std::string>>();
        const int before                      = failures;
        for (const char* chunk : {"1", "7"}) {
            const std::size_t size = std::stoul(chunk);
            gl::OutputParser parser(tools);
            std::string reasoning;
            std::string content;
            std::size_t calls = 0;
            const Json& steps = item.at("streaming").at(chunk);
            std::size_t step  = 0;
            for (std::size_t begin = 0; begin < ids.size(); begin += size, ++step) {
                for (std::size_t i = begin; i < std::min(ids.size(), begin + size); ++i) {
                    parser.push(pieces[i]);
                }
                std::string step_reasoning;
                std::string step_content;
                for (const auto& delta : parser.emit().deltas) {
                    (delta.channel == ninfer::OutputChannel::Reasoning ? step_reasoning
                                                                       : step_content) +=
                        delta.text;
                }
                const Json& want = steps.at(step);
                check(step_reasoning == want.at("reasoning").get<std::string>() &&
                          step_content == want.at("content").get<std::string>(),
                      "output " + name + " by " + chunk + ": step " + std::to_string(step) +
                          " publishes [" + step_reasoning + "|" + step_content + "]");
                const auto& got_calls = parser.tool_calls();
                check(got_calls.size() - calls == want.at("tool_calls").size(),
                      "output " + name + " by " + chunk + ": step " + std::to_string(step) +
                          " calls");
                for (std::size_t c = calls;
                     c < got_calls.size() && c - calls < want.at("tool_calls").size(); ++c) {
                    const Json& call = want.at("tool_calls").at(c - calls);
                    check(got_calls[c].name == call.at("name").get<std::string>() &&
                              got_calls[c].arguments_json == arguments_of(call),
                          "output " + name + " by " + chunk + ": call " + std::to_string(c) +
                              " is " + got_calls[c].name + " " + got_calls[c].arguments_json);
                }
                calls = got_calls.size();
                reasoning += step_reasoning;
                content += step_content;
            }
            check(step == steps.size(), "output " + name + " by " + chunk + ": step count");
            if (std::string(chunk) == "1") {
                std::size_t index   = 0;
                const auto messages = parser.messages();
                check(messages.size() == item.at("messages").size(),
                      "output " + name + ": message count");
                for (const Json& want : item.at("messages")) {
                    if (index >= messages.size()) { break; }
                    const auto& got = messages[index++];
                    const std::optional<std::string> recipient =
                        want.at("recipient").is_null()
                            ? std::nullopt
                            : std::optional<std::string>(want.at("recipient").get<std::string>());
                    check(got.recipient == recipient &&
                              got.body == want.at("body").get<std::string>() &&
                              got.closed == want.at("closed").get<bool>(),
                          "output " + name + ": message " + std::to_string(index - 1));
                }
            }
            gl::OutputTerminal terminal = parser.finish();
            for (const auto& delta : terminal.deltas) {
                (delta.channel == ninfer::OutputChannel::Reasoning ? reasoning : content) +=
                    delta.text;
            }
            const std::string want_content = item.at("content").is_null()
                                                 ? std::string()
                                                 : item.at("content").get<std::string>();
            check(reasoning == item.at("reasoning").get<std::string>(),
                  "output " + name + " by " + chunk + ": reasoning [" + reasoning + "]");
            check(content == want_content,
                  "output " + name + " by " + chunk + ": content [" + content + "]");
            check(terminal.tool_calls.size() == item.at("tool_calls").size(),
                  "output " + name + " by " + chunk + ": terminal calls");
            for (std::size_t c = 0;
                 c < std::min(terminal.tool_calls.size(), item.at("tool_calls").size()); ++c) {
                const Json& call = item.at("tool_calls").at(c);
                check(terminal.tool_calls[c].name == call.at("name").get<std::string>() &&
                          terminal.tool_calls[c].arguments_json == arguments_of(call),
                      "output " + name + " by " + chunk + ": terminal call " + std::to_string(c));
            }
        }
        if (failures == before) { ++passed; }
    }
    std::cout << "outputs: " << passed << "/" << fixture.at("outputs").size()
              << " identical to MuseGlimmerToolParser (whole, by 1 and by 7 tokens)\n";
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
        const gl::Tokenizer tokenizer(
            gl::TokenizerResources{.tokenizer_json         = tokenizer_json,
                                   .tokenizer_config_json  = tokenizer_config_json,
                                   .generation_config_json = generation_config_json});
        const auto chat = gl::CompiledChatTemplate::resolve(read_file(dir + "/chat_template.jinja"),
                                                            tokenizer.bos_token());
        const Json fixture = Json::parse(read_file(std::string(NINFER_SOURCE_DIR) +
                                                   "/tests/models/glimmer/frontend_fixture.json"));
        if (runs("texts")) {
            special_tokens(tokenizer);
            texts(tokenizer, fixture);
        }
        if (runs("random")) {
            if (const char* random = std::getenv("NINFER_TEST_GLIMMER_TOKENIZER_RANDOM");
                random != nullptr && *random != '\0') {
                random_texts(tokenizer, random);
            }
        }
        if (runs("conversations")) { conversations(tokenizer, chat, fixture); }
        if (runs("rejections")) { rejections(chat, fixture); }
        if (runs("outputs")) { outputs(tokenizer, fixture); }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "glimmer frontend: fixture ids, template renderings and refusals, parser "
                 "messages, channels and calls passed\n";
    return 0;
}
