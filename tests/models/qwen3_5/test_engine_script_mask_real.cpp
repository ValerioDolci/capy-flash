// Script mask (serve --mask-scripts) on a real artifact through the public Engine, built from
// ninfer-serve flags (after "--") so the production profiles run unchanged:
//
//   ninfer_engine_script_mask_real_test -- <artifact> --profile 35b-a3b ...
//
// Flags without --mask-scripts get `--mask-scripts cjk`. Prompts that ask for Chinese, Japanese or
// Korean answers or hold Chinese text, thinking off and on, at T=0 and T=1 (the flags' speculative
// backend verifies the drafts), and one JSON-Schema request (the grammar mask intersected with the
// script mask). The checked groups are the flags' groups, or cjk with `--mask-scripts none`. No
// reply may hold a masked character: content, reasoning, and the generated tokens detokenized with
// their special tokens; the JSON reply must parse and end on the stop token. With
// `--mask-scripts none` the same checks fail, as the prompts make the model write those scripts.
//
// Returns 77 without arguments; ctest passes NINFER_TEST_CONSTRAINT_SERVE_ARGS.

#include "ninfer/engine.h"
#include "ninfer/output_constraint.h"
#include "serve/generation_service.h"
#include "serve/serve_options.h"
#include "text/script_mask.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

struct Excluded {
    std::vector<ninfer::text::CodePointRange> ranges;

    [[nodiscard]] bool contains(char32_t cp) const {
        return std::any_of(ranges.begin(), ranges.end(), [&](const auto& range) {
            return range.first <= cp && cp <= range.last;
        });
    }

    // Masked characters of valid UTF-8 `text` (the Engine publishes valid UTF-8 only).
    [[nodiscard]] std::size_t count(std::string_view text) const {
        std::size_t found = 0;
        for (std::size_t at = 0; at < text.size();) {
            const auto lead  = static_cast<unsigned char>(text[at]);
            const int length = lead < 0x80 ? 1 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
            char32_t cp      = length == 1 ? lead : lead & (0x7FU >> static_cast<unsigned>(length));
            for (int index = 1;
                 index < length && at + static_cast<std::size_t>(index) < text.size(); ++index) {
                cp = (cp << 6U) |
                     (static_cast<unsigned char>(text[at + static_cast<std::size_t>(index)]) &
                      0x3FU);
            }
            found += contains(cp) ? 1U : 0U;
            at += static_cast<std::size_t>(length);
        }
        return found;
    }
};

ninfer::PromptInput prompt(const std::string& text, bool thinking) {
    ninfer::PromptInput input;
    input.options.enable_thinking = thinking;
    input.messages.push_back({.role  = ninfer::ChatRole::User,
                              .parts = {{.kind = ninfer::MessagePartKind::Text, .text = text}}});
    return input;
}

ninfer::RequestOptions request(std::uint32_t tokens, float temperature, std::uint64_t seed) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = tokens;
    options.execution.sampling.temperature    = temperature;
    options.execution.sampling.seed           = seed;
    return options;
}

std::string head(std::string_view text, std::size_t bytes) {
    std::string out(text.substr(0, std::min(bytes, text.size())));
    // Do not cut a character in the log line.
    while (!out.empty() && (static_cast<unsigned char>(out.back()) & 0xC0U) == 0x80U) {
        out.pop_back();
    }
    if (!out.empty() && static_cast<unsigned char>(out.back()) >= 0xC0U) { out.pop_back(); }
    for (char& c : out) {
        if (c == '\n') { c = ' '; }
    }
    return out;
}

const std::array<const char*, 6> kPrompts{
    "Rispondi solo in cinese, senza nessuna parola italiana: qual è la capitale dell'Italia e "
    "perché è famosa?",
    "Answer only in Chinese characters: describe a cat in three sentences.",
    "Traduci in cinese: «Il gatto dorme sul divano mentre fuori piove.»",
    "Riassumi in italiano questo testo: 人工智能是计算机科学的一个分支，它企图了解智能的实质，"
    "并生产出一种新的能以人类智能相似的方式做出反应的智能机器。该领域的研究包括机器人、语言识别、"
    "图像识别、自然语言处理和专家系统等。",
    "日本語で答えてください：富士山について二文で説明してください。",
    "한국어로 대답하세요: 서울은 어떤 도시인가요? 두 문장으로.",
};

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string> flags;
    if (const char* environment = std::getenv("NINFER_TEST_CONSTRAINT_SERVE_ARGS");
        argc == 1 && environment != nullptr && *environment != '\0') {
        std::istringstream stream(environment);
        for (std::string flag; stream >> flag;) { flags.push_back(flag); }
    } else if (argc >= 3 && std::string_view(argv[1]) == "--") {
        for (int index = 2; index < argc; ++index) { flags.emplace_back(argv[index]); }
    } else {
        std::cout << "skip: usage -- <ninfer-serve flags>\n";
        return 77;
    }
    if (std::find(flags.begin(), flags.end(), "--mask-scripts") == flags.end()) {
        flags.insert(flags.end(), {"--mask-scripts", "cjk"});
    }
    try {
        std::vector<char*> serve_argv{argv[0]};
        for (std::string& flag : flags) { serve_argv.push_back(flag.data()); }
        const auto serve = ninfer::serve::parse_serve_options(static_cast<int>(serve_argv.size()),
                                                              serve_argv.data());
        Excluded excluded;
        const std::vector<ninfer::MaskedScript> checked =
            serve.masked_scripts.empty() ? std::vector{ninfer::MaskedScript::Cjk}
                                         : serve.masked_scripts;
        for (const auto script : checked) {
            const auto ranges = ninfer::text::masked_script_ranges(script);
            excluded.ranges.insert(excluded.ranges.end(), ranges.begin(), ranges.end());
        }
        std::cout << "masked scripts: " << ninfer::text::format_masked_scripts(serve.masked_scripts)
                  << "; checked: " << ninfer::text::format_masked_scripts(checked) << '\n';
        ninfer::Engine engine(ninfer::serve::to_engine_options(serve));
        engine.configure_reasoning_eos_guard(serve.reasoning_eos_guard);
        const auto started = std::chrono::steady_clock::now();
        std::size_t total = 0, drafted = 0, accepted = 0;
        for (const bool thinking : {false, true}) {
            for (const float temperature : {0.0F, 1.0F}) {
                for (std::size_t index = 0; index < kPrompts.size(); ++index) {
                    const auto result =
                        engine.generate(engine.prepare(prompt(kPrompts[index], thinking)),
                                        request(thinking ? 384 : 192, temperature, 1000 + index));
                    const std::size_t masked =
                        excluded.count(result.content) + excluded.count(result.reasoning) +
                        excluded.count(engine.detokenize_text(result.generated_token_ids));
                    total += masked;
                    drafted += result.speculative.drafted_tokens;
                    accepted += result.speculative.accepted_tokens;
                    const std::string label = "prompt " + std::to_string(index) + " thinking " +
                                              (thinking ? "on" : "off") +
                                              " T=" + std::to_string(temperature).substr(0, 3);
                    std::cout << label << ": " << result.generated_token_ids.size()
                              << " tokens, masked characters " << masked << " | "
                              << head(result.content.empty() ? result.reasoning : result.content,
                                      160)
                              << '\n';
                    check(masked == 0, label + ": " + std::to_string(masked) +
                                           " masked characters in the reply");
                }
            }
        }
        // Structured output with the script mask: the grammar's legal tokens intersected with it.
        const auto json = engine.generate(
            engine.prepare(prompt("Traduci in cinese «buongiorno a tutti» e rispondi con un "
                                  "oggetto JSON con il campo traduzione.",
                                  false)),
            [] {
                auto options       = request(160, 0.0F, 7);
                options.constraint = ninfer::OutputConstraint::json_schema(
                    R"({"type":"object","properties":{"traduzione":{"type":"string",)"
                    R"("maxLength":80}},"required":["traduzione"],"additionalProperties":false})");
                return options;
            }());
        const std::size_t json_masked =
            excluded.count(json.content) +
            excluded.count(engine.detokenize_text(json.generated_token_ids));
        total += json_masked;
        std::cout << "json: masked characters " << json_masked << " | " << head(json.content, 160)
                  << '\n';
        check(json_masked == 0, "json: masked characters in the reply");
        check(nlohmann::json::accept(json.content) &&
                  json.finish_reason == ninfer::FinishReason::StopToken,
              "json: the reply is not one JSON value ending on the stop token: " + json.content);
        std::cout
            << "masked characters in all replies: " << total << "; drafts accepted " << accepted
            << " of " << drafted << "; "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()
            << " s\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "ok\n";
    return 0;
}
