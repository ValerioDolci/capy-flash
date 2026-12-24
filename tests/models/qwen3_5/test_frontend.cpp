#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/resources.h"

#include "models/qwen3_5/frontend/chat_template.h"
#include "models/qwen3_5/frontend/processor.h"
#include "models/qwen3_5/frontend/test_access.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend_fixture.h"
#include "models/vision/media_cache.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace qwen3_5_fixture;
using FrontendFactory = ninfer::models::qwen3_5::FrontendTestAccess;

using PublishedOutput = ninfer::models::qwen3_5::PublishedOutput;
namespace fi          = ninfer::models::qwen3_5::frontend;
namespace vision      = ninfer::models::vision;

constexpr std::string_view kThinkingControl =
    "\n\n Considering the limited time by the user, I have to give the solution based on the "
    "thinking directly now.\n</think>\n\n";
constexpr std::string_view kUtf8Replacement = "\xef\xbf\xbd";

constexpr ninfer::TokenId kByte80Token = fixture_byte_token(0x80);
constexpr ninfer::TokenId kByteE0Token = fixture_byte_token(0xe0);
constexpr ninfer::TokenId kByteEDToken = fixture_byte_token(0xed);
constexpr ninfer::TokenId kByteA0Token = fixture_byte_token(0xa0);
constexpr ninfer::TokenId kByteF4Token = fixture_byte_token(0xf4);
constexpr ninfer::TokenId kByte90Token = fixture_byte_token(0x90);
constexpr ninfer::TokenId kByteF5Token = fixture_byte_token(0xf5);
constexpr ninfer::TokenId kByteF0Token = fixture_byte_token(0xf0);
constexpr ninfer::TokenId kByte9FToken = fixture_byte_token(0x9f);
constexpr ninfer::TokenId kByte98Token = fixture_byte_token(0x98);
constexpr ninfer::TokenId kByteC2Token = fixture_byte_token(0xc2);
constexpr ninfer::TokenId kByteA2Token = fixture_byte_token(0xa2);

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

float bf16_value(std::uint16_t bits) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}

std::uint16_t bf16_bits(float value) {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7fffU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>(bits >> 16U);
}

const fi::CompiledChatTemplate& thinking_toggle_template() {
    static const fi::CompiledChatTemplate value =
        fi::CompiledChatTemplate::resolve(thinking_toggle_template_source());
    return value;
}

const fi::Tokenizer& fixture_tokenizer() {
    static const FrontendResources fixture = resources();
    static const fi::Tokenizer tokenizer(
        {.tokenizer_json         = fixture.tokenizer_json,
         .tokenizer_config_json  = fixture.tokenizer_config_json,
         .generation_config_json = fixture.generation_config_json});
    return tokenizer;
}

ninfer::PromptInput image_text_input(std::vector<std::uint8_t> bytes, std::string text,
                                     std::string source_name) {
    ninfer::MessagePart image;
    image.kind              = ninfer::MessagePartKind::Media;
    image.media.kind        = ninfer::MediaKind::Image;
    image.media.bytes       = std::move(bytes);
    image.media.media_type  = "image/x-portable-pixmap";
    image.media.source_name = std::move(source_name);

    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(std::move(image));
    if (!text.empty()) {
        message.parts.push_back(ninfer::MessagePart{
            .kind = ninfer::MessagePartKind::Text, .text = std::move(text), .media = {}});
    }
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    return input;
}

ninfer::PromptInput image_input() {
    ninfer::MessagePart image;
    image.kind              = ninfer::MessagePartKind::Media;
    image.media.kind        = ninfer::MediaKind::Image;
    image.media.bytes       = gradient_ppm();
    image.media.media_type  = "image/x-portable-pixmap";
    image.media.source_name = "inline.ppm";
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(std::move(image));
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    return input;
}

bool near(float actual, float expected) { return std::abs(actual - expected) < 1.0e-6F; }

constexpr std::array<std::uint8_t, 32> kGradientDigest{
    0x1e, 0x8c, 0xd9, 0x22, 0x40, 0xfa, 0x10, 0x62, 0x7b, 0x60, 0x86, 0x8e, 0xe9, 0x66, 0x41, 0xa2,
    0x4d, 0x21, 0xff, 0xc7, 0xe9, 0xa2, 0x2b, 0x34, 0xc0, 0xec, 0x99, 0x84, 0x6c, 0xa9, 0xa4, 0x8a,
};

std::string channel_text(const PublishedOutput& output, ninfer::OutputChannel channel) {
    std::string result;
    for (const ninfer::OutputDelta& delta : output) {
        if (delta.channel == channel) { result += delta.text; }
    }
    return result;
}

fi::ChatMessage chat_message(ninfer::ChatRole role, std::string content) {
    fi::ChatMessage message;
    message.role = role;
    message.parts.push_back(fi::ChatPart::text_part(std::move(content)));
    return message;
}

fi::RenderedChat render_chat(std::vector<fi::ChatMessage> messages,
                             fi::ChatRenderOptions options = {}) {
    return thinking_toggle_template().render(messages, std::move(options));
}

std::string render_chat_text(std::vector<fi::ChatMessage> messages,
                             fi::ChatRenderOptions options = {}) {
    return render_chat(std::move(messages), std::move(options)).text;
}

template <class Callable>
bool throws_invalid_argument(Callable&& callable) {
    try {
        callable();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

int test_invalid_public_part_enums(const Frontend& frontend) {
    ninfer::ChatMessage invalid_part_message;
    invalid_part_message.role = ninfer::ChatRole::User;
    invalid_part_message.parts.push_back(ninfer::MessagePart{
        .kind = static_cast<ninfer::MessagePartKind>(255), .text = "invalid", .media = {}});
    ninfer::PromptInput invalid_part;
    invalid_part.messages.push_back(std::move(invalid_part_message));

    ninfer::MessagePart media;
    media.kind       = ninfer::MessagePartKind::Media;
    media.media.kind = static_cast<ninfer::MediaKind>(255);
    media.media.bytes.push_back(0);
    ninfer::ChatMessage invalid_media_message;
    invalid_media_message.role = ninfer::ChatRole::User;
    invalid_media_message.parts.push_back(std::move(media));
    ninfer::PromptInput invalid_media;
    invalid_media.messages.push_back(std::move(invalid_media_message));

    int failures =
        check(throws_invalid_argument([&] { (void)frontend.prepare(std::move(invalid_part)); }),
              "invalid public message-part kind was accepted");
    failures +=
        check(throws_invalid_argument([&] { (void)frontend.prepare(std::move(invalid_media)); }),
              "invalid public media kind was accepted as video");
    return failures;
}

template <class Callable>
bool throws_processor_budget(Callable&& callable) {
    try {
        callable();
    } catch (const vision::MediaError& error) {
        return error.kind() == vision::MediaErrorKind::BudgetExceeded;
    }
    return false;
}

template <class Callable>
bool throws_context_length(Callable&& callable) {
    try {
        callable();
    } catch (const ninfer::RequestError& error) {
        // The Anthropic form clients read to compact: "prompt is too long: N tokens > M maximum".
        const std::string_view message = error.what();
        return error.kind() == ninfer::RequestErrorKind::ContextLengthExceeded &&
               message.starts_with("prompt is too long: ") && message.ends_with(" maximum");
    }
    return false;
}

int test_declared_frontend_semantics() {
    auto source                = resources();
    auto tokenizer             = nlohmann::json::parse(source.tokenizer_json);
    tokenizer["normalizer"]    = {{"type", "NFC"}};
    tokenizer["pre_tokenizer"] = nlohmann::json::parse(
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]})json");
    tokenizer["decoder"]  = {{"type", "ByteLevel"}};
    source.tokenizer_json = tokenizer.dump();
    const fi::Tokenizer supported(
        {source.tokenizer_json, source.tokenizer_config_json, source.generation_config_json});
    int failures =
        check(supported.encode("ABC e\xcc\x81") ==
                  std::vector<int>{fixture_byte_token('A'), fixture_byte_token('B'),
                                   fixture_byte_token('C'), fixture_byte_token(' '),
                                   fixture_byte_token(0xc3), fixture_byte_token(0xa9)},
              "declared NFC/ByteLevel tokenizer did not preserve case and compose Unicode");
    for (const auto& [path, value] : std::vector<std::pair<const char*, nlohmann::json>>{
             {"/normalizer/type", "Lowercase"},
             {"/pre_tokenizer/pretokenizers/0/pattern/Regex", "\\w+"},
             {"/pre_tokenizer/pretokenizers/1/add_prefix_space", true},
             {"/decoder/type", "WordPiece"},
             {"/model/dropout", 0.1},
             {"/model/ignore_merges", "yes"}}) {
        auto changed                                = tokenizer;
        changed[nlohmann::json::json_pointer(path)] = value;
        source.tokenizer_json                       = changed.dump();
        failures +=
            check(throws_invalid_argument([&] {
                      (void)fi::Tokenizer({source.tokenizer_json, source.tokenizer_config_json,
                                           source.generation_config_json});
                  }),
                  "unsupported declared tokenizer algorithm was accepted");
    }
    source.tokenizer_json = tokenizer.dump();
    for (auto member : {&FrontendResources::preprocessor_config_json,
                        &FrontendResources::video_preprocessor_config_json}) {
        auto original = nlohmann::json::parse(source.*member);
        for (const auto& [field, value] :
             std::vector<std::pair<const char*, nlohmann::json>>{{"do_normalize", false},
                                                                 {"do_rescale", false},
                                                                 {"do_resize", false},
                                                                 {"do_convert_rgb", false},
                                                                 {"resample", 2}}) {
            auto changed   = original;
            changed[field] = value;
            source.*member = changed.dump();
            failures += check(throws_invalid_argument([&] { (void)make_frontend(source); }),
                              "unsupported declared pixel pipeline was accepted");
            // An unselected component does not constrain Text-only startup.
            (void)make_frontend(source, false);
        }
        original["do_normalize"] = original["do_rescale"] = original["do_resize"] = true;
        original["do_convert_rgb"]                                                = true;
        original["resample"]                                                      = 3;
        source.*member                                                            = original.dump();
        (void)make_frontend(source);
    }
    return failures;
}

int test_tokenizer_config_merge() {
    const fi::Tokenizer& tokenizer = fixture_tokenizer();

    constexpr std::array<std::pair<const char*, int>, 7> appended = {{
        {"<|audio_start|>", 248070},
        {"<|audio_end|>", 248071},
        {"<tts_pad>", 248072},
        {"<tts_text_bos>", 248073},
        {"<tts_text_eod>", 248074},
        {"<tts_text_bos_single>", 248075},
        {"<|audio_pad|>", 248076},
    }};
    int failures                                                  = 0;
    for (const auto& [text, id] : appended) {
        const std::vector<int> encoded = tokenizer.encode(text);
        failures += check(encoded == std::vector<int>{id} && tokenizer.is_special_token(id) &&
                              tokenizer.decode_token_bytes(id) == text,
                          "tokenizer_config.json token did not merge exactly");
    }

    FrontendResources conflicting = resources();
    nlohmann::json config         = nlohmann::json::parse(conflicting.tokenizer_config_json);
    config["added_tokens_decoder"]["248045"]["special"] = false;
    conflicting.tokenizer_config_json                   = config.dump();
    failures += check(
        throws_invalid_argument([&] {
            fi::Tokenizer invalid({.tokenizer_json         = conflicting.tokenizer_json,
                                   .tokenizer_config_json  = conflicting.tokenizer_config_json,
                                   .generation_config_json = conflicting.generation_config_json});
        }),
        "conflicting tokenizer/tokenizer_config added-token definitions were accepted");
    return failures;
}

int test_bpe_merge_order() {
    const std::string tokenizer_json = nlohmann::json{
        {"model",
         {{"type", "BPE"},
          {"vocab", {{"a", 0}, {"aa", 1}, {"aaa", 2}, {"b", 3}, {"c", 4}, {"bc", 5}, {"abc", 6}}},
          {"merges",
           nlohmann::json::array(
               {nlohmann::json::array({"a", "a"}), nlohmann::json::array({"aa", "a"}),
                nlohmann::json::array({"b", "c"}), nlohmann::json::array({"a", "bc"})})}}},
        {"added_tokens",
         nlohmann::json::array()}}.dump();
    const std::string tokenizer_config_json =
        nlohmann::json{{"added_tokens_decoder", nlohmann::json::object()}}.dump();
    const fi::Tokenizer tokenizer({.tokenizer_json         = tokenizer_json,
                                   .tokenizer_config_json  = tokenizer_config_json,
                                   .generation_config_json = R"({"eos_token_id":0})"});
    return check(tokenizer.encode("aaa") == std::vector<int>{2} &&
                     tokenizer.encode("aaaa") == std::vector<int>({1, 1}) &&
                     tokenizer.encode("abc") == std::vector<int>{6},
                 "priority BPE changed rank or leftmost merge semantics");
}

// tokenizer.json "normalizer": null (Qwen4) is no normalization; an omitted normalizer stays NFC.
int test_null_normalizer() {
    auto source     = resources();
    auto tokenizer  = nlohmann::json::parse(source.tokenizer_json);
    const auto make = [&](const nlohmann::json& document) {
        return fi::Tokenizer(
            {document.dump(), source.tokenizer_config_json, source.generation_config_json});
    };
    constexpr std::string_view decomposed = "e\xcc\x81";
    const std::vector<int> composed{fixture_byte_token(0xc3), fixture_byte_token(0xa9)};
    const std::vector<int> raw{fixture_byte_token('e'), fixture_byte_token(0xcc),
                               fixture_byte_token(0x81)};
    int failures = 0;
    try {
        failures += check(make(tokenizer).encode(decomposed) == composed,
                          "an omitted normalizer no longer composes NFC");
        tokenizer["normalizer"]  = nullptr;
        const fi::Tokenizer none = make(tokenizer);
        constexpr std::array<std::size_t, 1> inside{1};
        failures += check(
            none.encode(decomposed) == raw &&
                none.encode_with_boundaries(decomposed, inside).boundaries.front().exact_frontier ==
                    1,
            "a null normalizer still normalized or lost an exact frontier");
    } catch (const std::exception& error) {
        std::cerr << "null normalizer: " << error.what() << '\n';
        ++failures;
    }
    return failures;
}

// model.ignore_merges (Qwen4): a pre-tokenized word found whole in the vocabulary is that token,
// whatever the merges would give; other words still go through the merges.
int test_ignore_merges() {
    const auto tokenizer = [](bool ignore_merges) {
        const std::string tokenizer_json = nlohmann::json{
            {"model",
             {{"type", "BPE"},
              {"vocab",
               {{"a", 0}, {"b", 1}, {"c", 2}, {"ab", 3}, {"bc", 4}, {"abc", 5}, {"\u0120", 6}}},
              {"merges", nlohmann::json::array({nlohmann::json::array({"b", "c"}),
                                                nlohmann::json::array({"a", "b"})})},
              {"ignore_merges", ignore_merges}}},
            {"added_tokens",
             nlohmann::json::array(
                 {added(7, "<think>")})}}.dump();
        const std::string tokenizer_config_json =
            nlohmann::json{{"added_tokens_decoder", nlohmann::json::object()}}.dump();
        return fi::Tokenizer({.tokenizer_json         = tokenizer_json,
                              .tokenizer_config_json  = tokenizer_config_json,
                              .generation_config_json = R"({"eos_token_id":0})"});
    };
    int failures = 0;
    try {
        const fi::Tokenizer merges = tokenizer(false);
        constexpr std::array<std::size_t, 1> after_ab{2};
        failures += check(merges.encode_with_boundaries("abc", {}, {}, {}, after_ab).input_ids ==
                              std::vector<int>({3, 2}),
                          "a run break did not tokenize the text on either side on its own");
        failures += check(merges.encode("abc") == std::vector<int>({0, 4}) &&
                              merges.encode("abc abc") == std::vector<int>({0, 4, 6, 0, 4}),
                          "ignore_merges=false no longer applies the merges to a whole word");
        const fi::Tokenizer whole = tokenizer(true);
        failures += check(whole.encode("abc") == std::vector<int>{5} &&
                              whole.encode("ab") == std::vector<int>{3} &&
                              whole.encode("abcab") == std::vector<int>({0, 4, 3}) &&
                              whole.encode("abc abc") == std::vector<int>({5, 6, 0, 4}) &&
                              whole.encode("abc<think>abc") == std::vector<int>({5, 7, 5}),
                          "ignore_merges did not emit whole vocabulary words as one token");
        constexpr std::array<std::size_t, 3> boundaries{1, 3, 0};
        const fi::BoundaryEncodedText encoded = whole.encode_with_boundaries("abc abc", boundaries);
        failures += check(encoded.input_ids == std::vector<int>({5, 6, 0, 4}) &&
                              !encoded.boundaries[0].exact_frontier &&
                              encoded.boundaries[0].stable_frontier == 0 &&
                              encoded.boundaries[1].exact_frontier == 1 &&
                              encoded.boundaries[2].exact_frontier == 0,
                          "ignore_merges changed the token frontiers of a whole word");
    } catch (const std::exception& error) {
        std::cerr << "ignore_merges tokenizer: " << error.what() << '\n';
        ++failures;
    }
    return failures;
}

int test_boundary_aware_tokenization() {
    const std::string tokenizer_json = nlohmann::json{
        {"model",
         {{"type", "BPE"},
          {"vocab", {{"a", 0}, {"b", 1}, {"c", 2}, {"bc", 3}, {"ab", 4}}},
          {"merges", nlohmann::json::array(
                         {nlohmann::json::array({"b", "c"}), nlohmann::json::array({"a", "b"})})}}},
        {"added_tokens",
         nlohmann::json::array()}}.dump();
    const std::string tokenizer_config_json =
        nlohmann::json{{"added_tokens_decoder", nlohmann::json::object()}}.dump();
    const fi::Tokenizer tokenizer({.tokenizer_json         = tokenizer_json,
                                   .tokenizer_config_json  = tokenizer_config_json,
                                   .generation_config_json = R"({"eos_token_id":0})"});
    constexpr std::array<std::size_t, 5> boundaries{2, 3, 0, 1, 2};
    const fi::BoundaryEncodedText encoded = tokenizer.encode_with_boundaries("abc", boundaries);
    int failures                          = check(
        encoded.input_ids == std::vector<int>({0, 3}) && encoded.boundaries.size() == 5 &&
            !encoded.boundaries[0].exact_frontier && encoded.boundaries[0].stable_frontier == 0 &&
            encoded.boundaries[1].exact_frontier == 2 &&
            encoded.boundaries[2].exact_frontier == 0 &&
            encoded.boundaries[3].exact_frontier == 1 && !encoded.boundaries[4].exact_frontier,
        "boundary-aware tokenizer changed crossing-token or result-order semantics");

    constexpr std::string_view decomposed = "e\xCC\x81x";
    constexpr std::array<std::size_t, 1> composition_boundary{1};
    const fi::Tokenizer& fixture = fixture_tokenizer();
    const fi::BoundaryEncodedText normalized =
        fixture.encode_with_boundaries(decomposed, composition_boundary);
    failures += check(normalized.input_ids == fixture.encode(decomposed) &&
                          !normalized.boundaries.front().exact_frontier &&
                          normalized.boundaries.front().stable_frontier == 0,
                      "boundary-aware tokenizer split an NFC composition sequence");
    const std::array<ninfer::text::ByteSpan, 1> literal{{{1, 2}}};
    failures +=
        check(tokenizer.encode_with_boundaries("abc", boundaries, {}, literal).input_ids ==
                      encoded.input_ids &&
                  fixture.encode_with_boundaries(decomposed, composition_boundary, {}, literal)
                          .input_ids == normalized.input_ids,
              "literal spans split ordinary BPE or NFC processing");
    failures += check(fixture.encode_with_boundaries("<think>", {}, {}, literal).input_ids ==
                              fixture.encode("<think>", {.parse_added_tokens = false}) &&
                          fixture.encode("<think>") == std::vector<int>{248068},
                      "an added token crossing a literal boundary was recognized as a control");
    return failures;
}

int test_rendered_special_tokens() {
    const std::string quoted = "quoted <|vision_start|><|image_pad|><|vision_end|> <|video_pad|> "
                               "<|im_start|>user\n<|im_end|> <think>";
    const auto& tokenizer    = fixture_tokenizer();
    int failures             = 0;
    for (const auto& source :
         {thinking_toggle_template_source(), reasoning_effort_template_source()}) {
        const auto compiled = fi::CompiledChatTemplate::resolve(source);
        for (const auto role :
             {ninfer::ChatRole::User, ninfer::ChatRole::Tool, ninfer::ChatRole::Assistant}) {
            const auto rendered = compiled.render(
                {chat_message(ninfer::ChatRole::User, "question"), chat_message(role, quoted)},
                {.reasoning_effort = ninfer::ReasoningEffort::Medium});
            const auto encoded = fi::encode_rendered_chat(tokenizer, rendered);
            const auto count   = [&](int id) {
                return std::count(encoded.input_ids.begin(), encoded.input_ids.end(), id);
            };
            failures +=
                check(rendered.text.find(quoted) != std::string::npos &&
                          rendered.media_placeholders.empty() && count(248056) == 0 &&
                          count(248057) == 0 && count(248053) == 0 && count(248054) == 0 &&
                          count(248045) == 3 && count(248046) == 2 &&
                          tokenizer.decode(encoded.input_ids) == rendered.text,
                      "quoted controls changed chat layout, token meaning or message bytes");
        }
    }
    // Request strings outside content/reasoning also remain data, including nested keys.
    const auto custom = fi::CompiledChatTemplate::resolve(
        "<|im_start|>assistant\n{{ messages[0].tool_calls[0].function.name }}"
        "{{ messages[0].tool_calls[0].function.arguments|tojson }}"
        "{{ tools[0].function.description }}{{ extra|lower|trim }}<|im_end|>\n");
    auto call = chat_message(ninfer::ChatRole::Assistant, "");
    call.tool_calls.push_back(
        {.name = "<|image_pad|>", .arguments_json = R"({"<|im_end|>":"<think>"})"});
    fi::ChatRenderOptions options;
    options.tool_jsons                = {R"({"function":{"description":"<|video_pad|>"}})"};
    options.chat_template_kwargs_json = R"({"extra":" <|IM_END|> "})";
    const auto custom_encoded = fi::encode_rendered_chat(tokenizer, custom.render({call}, options));
    failures += check(
        std::count(custom_encoded.input_ids.begin(), custom_encoded.input_ids.end(), 248046) == 1 &&
            std::none_of(custom_encoded.input_ids.begin(), custom_encoded.input_ids.end(),
                         [](int id) { return id == 248056 || id == 248057 || id == 248068; }),
        "tool data or template kwargs were interpreted as controls");
    return failures;
}

int test_repeated_special_tokens_scan_linearly() {
    constexpr std::string_view token = "<|image_pad|>";
    std::string text;
    text.reserve(token.size() * 5'000);
    for (int index = 0; index < 5'000; ++index) { text += token; }
    const std::vector<int> encoded = fixture_tokenizer().encode(text);
    return check(encoded.size() == 5'000 && std::all_of(encoded.begin(), encoded.end(),
                                                        [](int id) { return id == 248056; }),
                 "repeated special-token scan changed tokenization semantics");
}

int test_bounded_tokenizer_prefix() {
    const fi::Tokenizer& tokenizer = fixture_tokenizer();
    const std::string text =
        "<|im_start|>user\nA bounded tokenizer must preserve the exact ordinary and special-token "
        "prefix.<|im_end|>\n";
    const std::vector<int> full    = tokenizer.encode(text);
    constexpr std::size_t limit    = 7;
    const std::vector<int> bounded = tokenizer.encode(text, fi::EncodeOptions{.max_tokens = limit});
    const std::vector<int> roomy =
        tokenizer.encode(text, fi::EncodeOptions{.max_tokens = full.size() + 1U});
    return check(full.size() > limit && bounded.size() == limit &&
                     std::equal(bounded.begin(), bounded.end(), full.begin()) && roomy == full,
                 "bounded tokenizer output is not the exact prefix of unbounded tokenization");
}

int test_context_capacity_guard() {
    ninfer::PromptInput input;
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(ninfer::MessagePart{
        .kind = ninfer::MessagePartKind::Text, .text = "quoted <|image_pad|>", .media = {}});
    input.messages.push_back(std::move(message));

    const Frontend counting         = make_frontend(resources(), false);
    const std::uint32_t exact_count = counting.count_tokens(input);
    ninfer::models::qwen3_5::FrontendOptions exact_options;
    exact_options.vision_enabled = false;
    exact_options.max_context    = exact_count;
    const Frontend exact         = make_frontend(resources(), exact_options);
    int failures = check(exact.prepare(input).summary().prompt_tokens == exact_count,
                         "Frontend rejected a prompt exactly at max_context");

    ninfer::models::qwen3_5::FrontendOptions short_options = exact_options;
    short_options.max_context                              = exact_count - 1U;
    const Frontend short_frontend = make_frontend(resources(), short_options);
    failures += check(short_frontend.count_tokens(input) == exact_count,
                      "exact token counting was incorrectly bounded by max_context");
    failures += check(throws_context_length([&] { (void)short_frontend.prepare(input); }),
                      "Frontend accepted a text prompt at max_context + 1");

    std::vector<ninfer::TokenId> exact_tokens(exact_count, 0);
    failures += check(exact.prepare_tokens(exact_tokens).summary().prompt_tokens == exact_count,
                      "prepare_tokens rejected an exact-capacity token vector");
    exact_tokens.push_back(0);
    failures +=
        check(throws_context_length([&] { (void)exact.prepare_tokens(std::move(exact_tokens)); }),
              "prepare_tokens accepted a token vector at max_context + 1");

    ninfer::models::qwen3_5::FrontendOptions media_options = short_options;
    media_options.vision_enabled                           = true;
    const Frontend media_frontend = make_frontend(resources(), media_options);
    failures += check(throws_context_length([&] {
                          (void)media_frontend.prepare(
                              image_text_input({0}, std::string(64, 'x'), "must-not-decode.bin"));
                      }),
                      "over-capacity media prompt was not rejected before media decoding");

    std::atomic<int> control_checks{0};
    ninfer::PreparationControl cancelled_during_tokenization{
        .deadline     = {},
        .cancellation = ninfer::CancellationView(
            [&control_checks] { return control_checks.fetch_add(1) >= 2; }),
    };
    try {
        (void)media_frontend.prepare(
            image_text_input({0}, std::string(64, 'x'), "cancel-before-oversize.bin"),
            cancelled_during_tokenization);
        failures += check(false, "cancelled over-capacity media prompt completed successfully");
    } catch (const ninfer::RequestError& error) {
        failures +=
            check(error.kind() == ninfer::RequestErrorKind::Cancelled && control_checks.load() == 3,
                  "media over-capacity result took priority over tokenization cancellation");
    }
    return failures;
}

int test_selected_template_instruction_prefix() {
    fi::ChatRenderOptions no_generation;
    no_generation.add_generation_prompt = false;

    const std::string leading_developer =
        render_chat_text({chat_message(ninfer::ChatRole::Developer, "policy"),
                          chat_message(ninfer::ChatRole::User, "hi")},
                         no_generation);
    int failures = check(leading_developer == "<|im_start|>system\npolicy<|im_end|>\n"
                                              "<|im_start|>user\nhi<|im_end|>\n",
                         "leading developer did not use the existing Qwen system path");

    const std::string late_system =
        render_chat_text({chat_message(ninfer::ChatRole::User, "hi"),
                          chat_message(ninfer::ChatRole::System, "  current diagnostics  ")},
                         no_generation);
    failures += check(late_system == "<|im_start|>user\nhi<|im_end|>\n"
                                     "<|im_start|>system\ncurrent diagnostics<|im_end|>\n",
                      "late system turn was not rendered at its original position");
    failures += check(
        render_chat_text({chat_message(ninfer::ChatRole::User, "hi"),
                          chat_message(ninfer::ChatRole::Developer, "  current diagnostics  ")},
                         no_generation) == late_system,
        "developer and system did not lower to the same in-place Qwen block");

    const std::string stable_history =
        render_chat_text({chat_message(ninfer::ChatRole::System, "stable policy"),
                          chat_message(ninfer::ChatRole::User, "hi")},
                         no_generation);
    const std::string appended_diagnostics =
        render_chat_text({chat_message(ninfer::ChatRole::System, "stable policy"),
                          chat_message(ninfer::ChatRole::User, "hi"),
                          chat_message(ninfer::ChatRole::System, "current diagnostics")},
                         no_generation);
    failures += check(appended_diagnostics.starts_with(stable_history) &&
                          appended_diagnostics.substr(stable_history.size()) ==
                              "<|im_start|>system\ncurrent diagnostics<|im_end|>\n",
                      "appended diagnostics changed the stable serialized history prefix");
    const std::vector<int> stable_tokens   = fixture_tokenizer().encode(stable_history);
    const std::vector<int> appended_tokens = fixture_tokenizer().encode(appended_diagnostics);
    failures +=
        check(appended_tokens.size() > stable_tokens.size() &&
                  std::equal(stable_tokens.begin(), stable_tokens.end(), appended_tokens.begin()),
              "appended diagnostics changed the stable token prefix");

    fi::ChatRenderOptions tools = no_generation;
    tools.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"inspect","parameters":{"type":"object"}}})");
    const std::string tools_with_late_system =
        render_chat_text({chat_message(ninfer::ChatRole::System, "stable policy"),
                          chat_message(ninfer::ChatRole::User, "hi"),
                          chat_message(ninfer::ChatRole::System, "current diagnostics")},
                         tools);
    const std::size_t tools_position  = tools_with_late_system.find("# Tools");
    const std::size_t policy_position = tools_with_late_system.find("stable policy");
    const std::size_t user_position   = tools_with_late_system.find("<|im_start|>user\nhi");
    const std::size_t diagnostics_position =
        tools_with_late_system.find("<|im_start|>system\ncurrent diagnostics");
    failures +=
        check(tools_position != std::string::npos && policy_position != std::string::npos &&
                  user_position != std::string::npos && diagnostics_position != std::string::npos &&
                  tools_with_late_system.find("# Tools", tools_position + 1) == std::string::npos &&
                  tools_position < policy_position && policy_position < user_position &&
                  user_position < diagnostics_position,
              "late system duplicated or moved the leading tools/instruction block");

    const fi::RenderedChat generated =
        render_chat({chat_message(ninfer::ChatRole::User, "hi"),
                     chat_message(ninfer::ChatRole::System, "current diagnostics")});
    const std::string assistant_header = "<|im_start|>assistant\n";
    const std::size_t header           = generated.text.rfind(assistant_header);
    failures +=
        check(header != std::string::npos && generated.rewrite_checkpoint &&
                  generated.rewrite_checkpoint->kind ==
                      ninfer::models::qwen3_5::RewriteCheckpointKind::TurnClosure &&
                  generated.rewrite_checkpoint->offset == header + assistant_header.size() &&
                  generated.text.find("current diagnostics<|im_end|>\n", 0) < header,
              "late system was not included before the generation rewrite boundary");

    fi::ChatMessage invalid = chat_message(ninfer::ChatRole::System, "diagnostics");
    invalid.tool_calls.push_back({.id = "call", .name = "f", .arguments_json = "{}"});
    failures += check(throws_invalid_argument([&] {
                          (void)render_chat({chat_message(ninfer::ChatRole::User, "hi"), invalid},
                                            no_generation);
                      }),
                      "system turn carrying assistant tool metadata was accepted");

    // History tool calls whose arguments are not a JSON object (another backend's truncated output)
    // are a request error (std::invalid_argument -> 400), not a JSON parse exception (-> 500).
    const auto history_with = [&](const std::string& arguments) {
        fi::ChatMessage call = chat_message(ninfer::ChatRole::Assistant, "");
        call.tool_calls.push_back({.id = "call", .name = "weather", .arguments_json = arguments});
        fi::ChatMessage result = chat_message(ninfer::ChatRole::Tool, "sunny");
        result.tool_call_id    = "call";
        return std::vector<fi::ChatMessage>{chat_message(ninfer::ChatRole::User, "weather?"), call,
                                            result};
    };
    failures += check(!throws_invalid_argument([&] {
        (void)render_chat(history_with(R"({"city":"Rome"})"), no_generation);
    }) && !throws_invalid_argument([&] { (void)render_chat(history_with(""), no_generation); }),
                      "a valid tool-call history was refused");
    for (const std::string bad :
         {std::string(R"({"city": "Ro)"), std::string("[1, 2]"), std::string("not-json-yet")}) {
        failures += check(
            throws_invalid_argument([&] { (void)render_chat(history_with(bad), no_generation); }),
            ("tool-call history arguments '" + bad + "' did not raise std::invalid_argument")
                .c_str());
    }

    fi::ChatMessage media_instruction = chat_message(ninfer::ChatRole::Developer, "diagnostics");
    media_instruction.parts.push_back(fi::ChatPart::image({}));
    failures +=
        check(throws_invalid_argument([&] {
                  (void)render_chat({chat_message(ninfer::ChatRole::User, "hi"), media_instruction},
                                    no_generation);
              }),
              "developer turn carrying media was accepted");

    fi::ChatMessage invalid_role = chat_message(ninfer::ChatRole::User, "bad");
    invalid_role.role            = static_cast<ninfer::ChatRole>(255);
    failures +=
        check(throws_invalid_argument([&] {
                  (void)render_chat({chat_message(ninfer::ChatRole::User, "hi"), invalid_role},
                                    no_generation);
              }),
              "invalid typed chat role was accepted");
    return failures;
}

int test_assistant_continuation() {
    fi::ChatRenderOptions options;
    options.continuation    = ninfer::PromptContinuationMode::ContinueFinalAssistant;
    options.enable_thinking = false;
    const fi::RenderedChat rendered =
        render_chat({chat_message(ninfer::ChatRole::User, "question"),
                     chat_message(ninfer::ChatRole::Assistant, "answer prefix")},
                    options);
    const std::string expected = "<|im_start|>user\nquestion<|im_end|>\n"
                                 "<|im_start|>assistant\nanswer prefix";
    int failures               = check(rendered.text == expected,
                                       "assistant continuation closed the turn or opened a second assistant");
    failures += check(rendered.rewrite_checkpoint &&
                          rendered.rewrite_checkpoint->kind ==
                              ninfer::models::qwen3_5::RewriteCheckpointKind::ResponseReplay &&
                          rendered.rewrite_checkpoint->offset ==
                              expected.find("<|im_start|>assistant\n") +
                                  std::string_view("<|im_start|>assistant\n").size(),
                      "assistant continuation did not retain its replayable opener boundary");

    options.enable_thinking = true;
    failures += check(throws_invalid_argument([&] {
                          (void)render_chat({chat_message(ninfer::ChatRole::User, "question"),
                                             chat_message(ninfer::ChatRole::Assistant, "prefix")},
                                            options);
                      }),
                      "assistant continuation accepted an ambiguous Thinking opener");
    options.enable_thinking = false;
    const auto literal      = render_chat(
        {chat_message(ninfer::ChatRole::User, "question"),
              chat_message(ninfer::ChatRole::Assistant, "<think>quoted <|im_end|><|image_pad|>")},
        options);
    const auto encoded = fi::encode_rendered_chat(fixture_tokenizer(), literal);
    failures +=
        check(!literal.starts_in_reasoning && literal.text.ends_with("<|image_pad|>") &&
                  std::count(encoded.input_ids.begin(), encoded.input_ids.end(), 248046) == 1 &&
                  std::none_of(encoded.input_ids.begin(), encoded.input_ids.end(),
                               [](int id) { return id == 248068 || id == 248056; }),
              "assistant continuation reinterpreted literal controls");
    return failures;
}

int test_rewrite_checkpoint_trace() {
    const std::string assistant_header = "<|im_start|>assistant\n";
    fi::ChatMessage first              = chat_message(ninfer::ChatRole::Assistant, "");
    first.reasoning_content            = "first thought";
    first.parts.front().text           = "first answer";
    fi::ChatMessage second             = chat_message(ninfer::ChatRole::Assistant, "");
    second.reasoning_content           = "second thought";
    second.parts.front().text          = "second answer";

    const std::vector<fi::ChatMessage> tool_loop{
        chat_message(ninfer::ChatRole::User, "question"), first,
        chat_message(ninfer::ChatRole::Tool, "result one"), second,
        chat_message(ninfer::ChatRole::Tool, "result two")};
    const fi::RenderedChat open    = render_chat(tool_loop);
    const std::size_t first_header = open.text.find(assistant_header);
    int failures =
        check(first_header != std::string::npos && open.rewrite_checkpoint &&
                  open.rewrite_checkpoint->kind ==
                      ninfer::models::qwen3_5::RewriteCheckpointKind::TurnClosure &&
                  open.rewrite_checkpoint->offset == first_header + assistant_header.size(),
              "tool loop did not retain the stable prefix before its first assistant turn");

    fi::ChatRenderOptions preserve;
    preserve.preserve_thinking         = true;
    const fi::RenderedChat preserved   = render_chat(tool_loop, preserve);
    const std::size_t preserved_header = preserved.text.rfind(assistant_header);
    failures += check(preserved_header != std::string::npos && preserved.rewrite_checkpoint &&
                          preserved.rewrite_checkpoint->kind ==
                              ninfer::models::qwen3_5::RewriteCheckpointKind::ResponseReplay &&
                          preserved.rewrite_checkpoint->offset ==
                              preserved_header + assistant_header.size() &&
                          preserved.text.ends_with("<think>\n"),
                      "preserve_thinking did not checkpoint at the end of the generation opener");

    preserve.enable_thinking             = false;
    const fi::RenderedChat nonthinking   = render_chat(tool_loop, preserve);
    const std::size_t nonthinking_header = nonthinking.text.rfind(assistant_header);
    failures +=
        check(nonthinking_header != std::string::npos && nonthinking.rewrite_checkpoint &&
                  nonthinking.rewrite_checkpoint->kind ==
                      ninfer::models::qwen3_5::RewriteCheckpointKind::ResponseReplay &&
                  nonthinking.rewrite_checkpoint->offset ==
                      nonthinking_header + assistant_header.size() &&
                  nonthinking.text.ends_with("<think>\n\n</think>\n\n"),
              "non-thinking response replay did not checkpoint at the end of its generation "
              "opener");

    std::vector<fi::ChatMessage> next_turn = tool_loop;
    next_turn.push_back(chat_message(ninfer::ChatRole::User, "next question"));
    const fi::RenderedChat next    = render_chat(next_turn);
    const std::size_t final_header = next.text.rfind(assistant_header);
    failures +=
        check(final_header != std::string::npos && next.rewrite_checkpoint &&
                  next.rewrite_checkpoint->kind ==
                      ninfer::models::qwen3_5::RewriteCheckpointKind::TurnClosure &&
                  next.rewrite_checkpoint->offset == final_header + assistant_header.size(),
              "new user turn did not move the rewrite boundary to the end of its generation "
              "opener");

    const fi::RenderedChat branch =
        render_chat({chat_message(ninfer::ChatRole::User, "question"),
                     chat_message(ninfer::ChatRole::User, "summarize the conversation")},
                    preserve);
    const fi::RenderedChat source =
        render_chat({chat_message(ninfer::ChatRole::User, "question")}, preserve);
    failures += check(
        source.rewrite_checkpoint &&
            source.rewrite_checkpoint->kind ==
                ninfer::models::qwen3_5::RewriteCheckpointKind::ResponseReplay &&
            branch.text.starts_with(source.text.substr(0, source.rewrite_checkpoint->offset -
                                                              assistant_header.size())) &&
            !branch.text.starts_with(source.text.substr(0, source.rewrite_checkpoint->offset)),
        "a replacement user suffix must diverge at the opener before the checkpoint");

    fi::ChatRenderOptions no_generation;
    no_generation.add_generation_prompt = false;
    const fi::RenderedChat no_assistant =
        render_chat({chat_message(ninfer::ChatRole::User, "question")}, no_generation);
    failures += check(!no_assistant.rewrite_checkpoint,
                      "boundary-less prompt unexpectedly published a rewrite boundary");

    no_generation.preserve_thinking                     = true;
    const fi::RenderedChat preserved_without_generation = render_chat(tool_loop, no_generation);
    failures += check(!preserved_without_generation.rewrite_checkpoint,
                      "response-replay boundary was published without a generation opener");
    no_generation.preserve_thinking = false;

    const fi::RenderedChat wrapped = render_chat(
        {chat_message(ninfer::ChatRole::User, "question"), first,
         chat_message(ninfer::ChatRole::User, "<tool_response>compat result</tool_response>"),
         second},
        no_generation);
    const std::size_t wrapped_first = wrapped.text.find(assistant_header);
    failures +=
        check(wrapped.rewrite_checkpoint &&
                  wrapped.rewrite_checkpoint->kind ==
                      ninfer::models::qwen3_5::RewriteCheckpointKind::TurnClosure &&
                  wrapped.rewrite_checkpoint->offset == wrapped_first + assistant_header.size(),
              "bare tool-response wrapper incorrectly advanced the real user turn");
    return failures;
}

int test_selected_template_recovery_boundary() {
    auto assistant              = chat_message(ninfer::ChatRole::Assistant, "answer");
    assistant.reasoning_content = "retained reasoning";
    const std::vector<std::vector<fi::ChatMessage>> histories{
        {chat_message(ninfer::ChatRole::User, "question"), assistant,
         chat_message(ninfer::ChatRole::Tool, "result")},
        {chat_message(ninfer::ChatRole::Tool, "imported result"), assistant}};
    int failures = 0;
    for (const auto& history : histories) {
        const auto qwen36 = thinking_toggle_template().render(history);
        const auto qwen38 =
            fi::CompiledChatTemplate::resolve(reasoning_effort_template_source()).render(history);
        failures +=
            check(qwen36.rewrite_checkpoint && qwen38.rewrite_checkpoint &&
                      qwen36.rewrite_checkpoint->offset ==
                          qwen36.text.find("<|im_start|>assistant\n") +
                              std::string_view("<|im_start|>assistant\n").size() &&
                      qwen38.rewrite_checkpoint->offset ==
                          qwen38.text.rfind("<|im_start|>assistant\n") +
                              std::string_view("<|im_start|>assistant\n").size(),
                  "recovery candidates ignored the selected template's default history policy");
    }
    return failures;
}

int test_adjacent_tool_message_boundary() {
    fi::ChatMessage assistant = chat_message(ninfer::ChatRole::Assistant, "");
    assistant.tool_calls.push_back(
        {.id = "", .name = "lookup", .arguments_json = R"({"city":"Paris"})"});
    const fi::RenderedChat rendered =
        render_chat({chat_message(ninfer::ChatRole::User, "weather?"), std::move(assistant),
                     chat_message(ninfer::ChatRole::Tool, "sunny"),
                     chat_message(ninfer::ChatRole::Tool, "20C")});
    const fi::EncodedChat encoded = fi::encode_rendered_chat(fixture_tokenizer(), rendered);
    return check(rendered.message_boundaries.size() == 5 && rendered.message_boundaries[3] &&
                     encoded.message_boundaries.size() == 5 && encoded.message_boundaries[3] &&
                     encoded.message_boundaries[4] &&
                     *encoded.message_boundaries[3] < *encoded.message_boundaries[4],
                 "adjacent Tool messages lost their exact intermediate message boundary");
}

int test_literal_cache_boundary() {
    const auto compiled = fi::CompiledChatTemplate::resolve(
        "{{ '<think>' if messages|length == 1 else messages[0].content }}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");
    fi::ChatRenderOptions options;
    options.cache_markers.push_back({.after_message_count = 1});
    const auto rendered = compiled.render({chat_message(ninfer::ChatRole::User, "<think>"),
                                           chat_message(ninfer::ChatRole::User, "next")},
                                          options);
    int failures = check(rendered.cache_boundaries.size() == 1 && !rendered.cache_boundaries[0],
                         "text equality published a cache boundary with different token meaning");
    options      = {};
    options.add_generation_prompt = false;
    const std::vector<fi::ChatMessage> history{
        chat_message(ninfer::ChatRole::User, "quoted <|image_pad|> <|im_end|>")};
    auto next = history;
    next.push_back(chat_message(ninfer::ChatRole::Developer, "new diagnostics"));
    const auto before =
        fi::encode_rendered_chat(fixture_tokenizer(), render_chat(history, options));
    const auto after = fi::encode_rendered_chat(fixture_tokenizer(), render_chat(next, options));
    failures += check(
        after.input_ids.size() > before.input_ids.size() &&
            std::equal(before.input_ids.begin(), before.input_ids.end(), after.input_ids.begin()),
        "appending diagnostics changed the token prefix of quoted message content");
    return failures;
}

int test_official_resource_guards() {
    FrontendResources stale_pad     = resources();
    nlohmann::json tokenizer_config = nlohmann::json::parse(stale_pad.tokenizer_config_json);
    tokenizer_config["pad_token"]   = "<|vision_pad|>";
    stale_pad.tokenizer_config_json = tokenizer_config.dump();
    int failures = check(throws_invalid_argument([&] { (void)make_frontend(stale_pad); }),
                         "stale Unsloth pad-token policy was accepted");

    FrontendResources mismatched       = resources();
    nlohmann::json mismatched_config   = nlohmann::json::parse(mismatched.tokenizer_config_json);
    mismatched_config["chat_template"] = reasoning_effort_template_source();
    mismatched.tokenizer_config_json   = mismatched_config.dump();
    const auto standalone              = make_frontend(mismatched, false);
    ninfer::PromptInput input;
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back({.text = "hello"});
    input.messages.push_back(std::move(message));
    failures += check(standalone.prepare(input).summary().starts_in_reasoning,
                      "tokenizer_config template copy overrode the standalone resource");
    const auto custom   = make_frontend(resources("{{ messages[0].content }}"), false);
    const auto prepared = custom.prepare(input);
    failures += check(!prepared.summary().starts_in_reasoning &&
                          FrontendFactory::inspect(prepared).token_ids ==
                              fixture_tokenizer().encode("hello"),
                      "custom template source was not executed");

    return failures;
}

int test_template_file_execution() {
    struct Temporary {
        std::filesystem::path path =
            std::filesystem::temp_directory_path() /
            ("ninfer-chat-template-" +
             std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
             ".jinja");

        ~Temporary() {
            std::error_code error;
            std::filesystem::remove(path, error);
        }
    } file;

    const std::string source = "{% for m in messages %}{{ m.role }}:{{ m.content }}|{% endfor %}"
                               "{{ style|default('plain') }}/{{ extra is none }}"
                               "{{ '<|im_start|>assistant\\n' }}";
    {
        std::ofstream stream(file.path);
        stream << source;
    }
    ninfer::models::qwen3_5::FrontendOptions options;
    options.vision_enabled     = false;
    options.chat_template_path = file.path;
    const auto overridden      = make_frontend(resources("{{ messages[0].content }}"), options);
    {
        std::ofstream stream(file.path);
        stream << "changed after startup";
    }
    ninfer::PromptInput input;
    for (const auto role :
         {ninfer::ChatRole::User, ninfer::ChatRole::System, ninfer::ChatRole::Developer}) {
        ninfer::ChatMessage message;
        message.role = role;
        message.parts.push_back({.text = "text"});
        input.messages.push_back(std::move(message));
    }
    input.options.enable_thinking           = true;
    input.options.chat_template_kwargs_json = R"({"style":"custom","extra":null})";
    const auto prepared                     = overridden.prepare(input);
    const auto expected                     = fixture_tokenizer().encode(
        "user:text|system:text|developer:text|custom/True<|im_start|>assistant\n");
    int failures = check(
        FrontendFactory::inspect(prepared).token_ids == expected &&
            !prepared.summary().starts_in_reasoning &&
            overridden.count_tokens(input) == expected.size(),
        "external source, ordered roles, kwargs, or rendered thinking state were not respected");
    const auto embedded = make_frontend(resources(source), false);
    const auto same     = embedded.prepare(input);
    failures += check(FrontendFactory::inspect(same).token_ids == expected,
                      "embedded and external copies of the same template rendered differently");
    const auto rejects_system = make_frontend(
        resources("{% for m in messages %}{% if m.role == 'system' %}{{ raise_exception('template "
                  "declines system') }}{% endif %}{% endfor %}ok"),
        false);
    failures += check(throws_invalid_argument([&] { (void)rejects_system.prepare(input); }),
                      "engine replaced a template's own role rule");
    input.options.chat_template_kwargs_json = R"({"messages":[]})";
    failures += check(throws_invalid_argument([&] { (void)overridden.prepare(input); }),
                      "template kwargs overwrote engine-owned messages");
    {
        std::ofstream stream(file.path);
        stream << "{% if %}";
    }
    failures += check(throws_invalid_argument([&] { (void)make_frontend(resources(), options); }),
                      "malformed external template passed startup parsing");
    return failures;
}

int test_media_token_ids_come_from_tokenizer() {
    auto source    = resources();
    auto tokenizer = nlohmann::json::parse(source.tokenizer_json);
    auto config    = nlohmann::json::parse(source.tokenizer_config_json);
    for (auto& token : tokenizer["added_tokens"]) {
        if (token["content"] == "<|image_pad|>") { token["id"] = 1600; }
    }
    config["added_tokens_decoder"]["1600"] = config["added_tokens_decoder"]["248056"];
    config["added_tokens_decoder"].erase("248056");
    source.tokenizer_json        = tokenizer.dump();
    source.tokenizer_config_json = config.dump();
    const auto frontend          = make_frontend(source);
    const auto prompt            = frontend.prepare(image_input());
    const auto& data             = FrontendFactory::inspect(prompt);
    return check(data.has_media() &&
                     std::count(data.token_ids.begin(), data.token_ids.end(), 1600) > 0 &&
                     std::count(data.token_ids.begin(), data.token_ids.end(), 248056) == 0,
                 "Vision preparation ignored the loaded image token ID");
}

// Reasoning-close retry (serve --reasoning-close-retry): the chat prompt plus the reply so far
// and the canonical close, continuing in content with the chat prompt's identity.
int test_reasoning_continuation(const Frontend& frontend) {
    const auto text_input = [](std::optional<bool> thinking) {
        ninfer::ChatMessage message;
        message.role = ninfer::ChatRole::User;
        message.parts.push_back(
            ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
        ninfer::PromptInput input;
        input.messages.push_back(std::move(message));
        input.options.enable_thinking = thinking;
        return input;
    };
    const ninfer::ReasoningGuardTokens tokens = frontend.reasoning_guard_tokens();
    int failures          = check(!tokens.close_suffix.empty() && !tokens.stop_token_ids.empty() &&
                                      tokens.think_close.size() == 1,
                                  "reasoning guard tokens are incomplete");
    const auto base       = frontend.prepare(text_input(std::nullopt));
    const auto& base_data = FrontendFactory::inspect(base);
    std::vector<ninfer::TokenId> appended{fixture_byte_token('o'), fixture_byte_token('k')};
    appended.insert(appended.end(), tokens.close_suffix.begin(), tokens.close_suffix.end());
    const auto continued = frontend.prepare_continuation(text_input(std::nullopt), appended);
    const auto& data     = FrontendFactory::inspect(continued);
    std::vector<ninfer::TokenId> expected = base_data.token_ids;
    expected.insert(expected.end(), appended.begin(), appended.end());
    failures +=
        check(data.token_ids == expected && !data.starts_in_reasoning &&
                  data.identity.rewrite_checkpoint &&
                  data.identity.rewrite_checkpoint->frontier ==
                      base_data.identity.rewrite_checkpoint->frontier &&
                  data.position_axis(0).back() == static_cast<std::int32_t>(expected.size() - 1U) &&
                  data.frontend_state == base_data.frontend_state,
              "reasoning continuation did not append the reply and close to the chat "
              "prompt, or did not continue in content");
    failures += check(throws_invalid_argument([&] {
                          (void)frontend.prepare_continuation(text_input(false), appended);
                      }),
                      "reasoning continuation accepted a prompt that does not start in thinking");

    // A continuation must not register the chat prompt's capture points: as a conversation it has
    // no sampling hidden at those mid-prompt frontiers, and a later request matching one exactly
    // plans a zero-suffix reuse that dies on the missing tail hidden (engine-wide failure).
    {
        ninfer::PromptInput marked        = text_input(std::nullopt);
        constexpr std::string_view stable = "stable cache section.";
        ninfer::ChatMessage system;
        system.role = ninfer::ChatRole::System;
        system.parts.push_back(ninfer::MessagePart{
            .kind = ninfer::MessagePartKind::Text, .text = std::string(stable), .media = {}});
        system.parts.push_back(ninfer::MessagePart{.kind  = ninfer::MessagePartKind::Text,
                                                   .text  = "\ndynamic working directory",
                                                   .media = {}});
        marked.messages.insert(marked.messages.begin(), std::move(system));
        marked.context_cache.markers.push_back(ninfer::PromptCacheMarker{
            .kind     = ninfer::PromptCacheMarkerKind::SharedStablePrefix,
            .location = ninfer::PromptCacheMarkerLocation::LeadingInstructionBoundary,
            .leading_instruction_bytes = static_cast<std::uint32_t>(stable.size()),
        });
        const auto marked_base = frontend.prepare(marked);
        failures +=
            check(!FrontendFactory::inspect(marked_base).context_cache.opportunities.empty(),
                  "the marker fixture produced no capture opportunity");
        const auto continued_marked = frontend.prepare_continuation(std::move(marked), appended);
        failures +=
            check(FrontendFactory::inspect(continued_marked).context_cache.opportunities.empty(),
                  "a continuation still registers the chat prompt's capture points");
    }

    // A prompt with an image keeps its M-RoPE positions and Vision items; the appended text
    // continues at index + rope_delta on every axis, where decoding would have placed it.
    {
        const auto media_base  = frontend.prepare(image_text_input(gradient_ppm(), "x", "g.ppm"));
        const auto& base_media = FrontendFactory::inspect(media_base);
        const auto continued_media =
            frontend.prepare_continuation(image_text_input(gradient_ppm(), "x", "g.ppm"), appended);
        const auto& media           = FrontendFactory::inspect(continued_media);
        const std::size_t old_count = base_media.token_ids.size();
        const std::size_t count     = old_count + appended.size();
        bool positions_ok           = media.token_ids.size() == count &&
                            media.positions.size() == count * 3 &&
                            media.token_types.size() == count;
        for (int axis = 0; positions_ok && axis < 3; ++axis) {
            const auto base_axis = base_media.position_axis(axis);
            const auto axis_view = media.position_axis(axis);
            positions_ok = std::equal(base_axis.begin(), base_axis.end(), axis_view.begin());
            for (std::size_t index = old_count; positions_ok && index < count; ++index) {
                positions_ok =
                    axis_view[index] == static_cast<std::int32_t>(index) + base_media.rope_delta &&
                    media.token_types[index] == 0;
            }
        }
        failures += check(base_media.has_media() && base_media.starts_in_reasoning &&
                              base_media.rope_delta != 0 && media.has_media() &&
                              media.vision_items.size() == base_media.vision_items.size() &&
                              media.rope_delta == base_media.rope_delta &&
                              !media.starts_in_reasoning && positions_ok &&
                              std::equal(base_media.token_ids.begin(), base_media.token_ids.end(),
                                         media.token_ids.begin()),
                          "media reasoning continuation broke the M-RoPE positions or the prompt");
    }
    return failures;
}

int test_text_and_image_prepare(const Frontend& frontend) {
    ninfer::ChatMessage text_message;
    text_message.role = ninfer::ChatRole::User;
    text_message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput text_input;
    text_input.messages.push_back(std::move(text_message));
    auto text             = frontend.prepare(std::move(text_input));
    const auto& text_data = FrontendFactory::inspect(text);
    const std::vector<ninfer::TokenId> expected{248045,
                                                fixture_byte_token('u'),
                                                fixture_byte_token('s'),
                                                fixture_byte_token('e'),
                                                fixture_byte_token('r'),
                                                32,
                                                0,
                                                248046,
                                                32,
                                                248045,
                                                31,
                                                248068,
                                                32};
    int failures =
        check(text_data.token_ids == expected, "text frontend did not render/tokenize chat");
    failures += check(text_data.identity.rewrite_checkpoint &&
                          text_data.identity.rewrite_checkpoint->kind ==
                              ninfer::models::qwen3_5::RewriteCheckpointKind::TurnClosure &&
                          text_data.identity.rewrite_checkpoint->frontier == 11 &&
                          text_data.starts_in_reasoning && !text_data.has_media(),
                      "text frontend did not preserve prefix/thinking identity");
    failures +=
        check(text_data.position_axis(0).back() == 12 && text_data.position_axis(1).back() == 12 &&
                  text_data.position_axis(2).back() == 12,
              "text frontend did not construct axis-major positions");

    ninfer::ChatMessage preserved_message;
    preserved_message.role = ninfer::ChatRole::User;
    preserved_message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput preserved_input;
    preserved_input.messages.push_back(std::move(preserved_message));
    preserved_input.options.preserve_thinking = true;
    const auto preserved_prompt               = frontend.prepare(std::move(preserved_input));
    const auto& preserved_data                = FrontendFactory::inspect(preserved_prompt);
    failures += check(preserved_data.identity.rewrite_checkpoint &&
                          preserved_data.identity.rewrite_checkpoint->kind ==
                              ninfer::models::qwen3_5::RewriteCheckpointKind::ResponseReplay &&
                          preserved_data.identity.rewrite_checkpoint->frontier == 11 &&
                          preserved_data.identity.rewrite_checkpoint->frontier <
                              preserved_data.token_ids.size(),
                      "preserve-thinking prompt did not publish a pre-generation response "
                      "checkpoint");

    ninfer::ChatMessage nonthinking_message;
    nonthinking_message.role = ninfer::ChatRole::User;
    nonthinking_message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput nonthinking_input;
    nonthinking_input.messages.push_back(std::move(nonthinking_message));
    nonthinking_input.options.preserve_thinking = true;
    nonthinking_input.options.enable_thinking   = false;
    const auto nonthinking_prompt               = frontend.prepare(std::move(nonthinking_input));
    const auto& nonthinking_data                = FrontendFactory::inspect(nonthinking_prompt);
    failures +=
        check(nonthinking_data.identity.rewrite_checkpoint &&
                  nonthinking_data.identity.rewrite_checkpoint->kind ==
                      ninfer::models::qwen3_5::RewriteCheckpointKind::ResponseReplay &&
                  nonthinking_data.identity.rewrite_checkpoint->frontier == 11 &&
                  std::find(nonthinking_data.identity.rewrite_execution_frontiers.begin(),
                            nonthinking_data.identity.rewrite_execution_frontiers.end(),
                            11U) != nonthinking_data.identity.rewrite_execution_frontiers.end() &&
                  nonthinking_data.identity.rewrite_checkpoint->frontier <
                      nonthinking_data.token_ids.size() &&
                  !nonthinking_data.starts_in_reasoning,
              "non-thinking prompt did not publish a pre-generation response checkpoint");

    ninfer::MessagePart image;
    image.kind              = ninfer::MessagePartKind::Media;
    image.media.kind        = ninfer::MediaKind::Image;
    image.media.bytes       = gradient_ppm();
    image.media.media_type  = "image/x-portable-pixmap";
    image.media.source_name = "inline.ppm";
    ninfer::ChatMessage image_message;
    image_message.role = ninfer::ChatRole::User;
    image_message.parts.push_back(std::move(image));
    ninfer::PromptInput image_input;
    image_input.messages.push_back(std::move(image_message));
    image_input.context_cache.markers.push_back(ninfer::PromptCacheMarker{
        .after_message_count      = 1,
        .kind                     = ninfer::PromptCacheMarkerKind::PrivateLongAnchor,
        .location                 = ninfer::PromptCacheMarkerLocation::MessagePartBoundary,
        .after_message_part_count = 1,
    });
    auto prepared             = frontend.prepare(std::move(image_input));
    const auto& prepared_data = FrontendFactory::inspect(prepared);
    failures += check(prepared_data.has_media() && prepared_data.vision_items.size() == 1,
                      "image frontend did not retain one Vision item");
    if (!prepared_data.vision_items.empty()) {
        const auto& item = prepared_data.vision_items.front();
        failures +=
            check(item.grid.temporal == 1 && item.grid.height == 4 && item.grid.width == 4 &&
                      item.patch_count == 16 && item.content_digest == kGradientDigest &&
                      item.token_spans.size() == 1 && item.token_spans.front().count == 4,
                  "image frontend grid/patch/placeholder geometry is incorrect");
        if (!item.token_spans.empty()) {
            const std::size_t span = item.token_spans.front().begin;
            failures += check(
                prepared_data.position_axis(0)[span] == prepared_data.position_axis(1)[span] &&
                    prepared_data.position_axis(1)[span] == prepared_data.position_axis(2)[span] &&
                    prepared_data.position_axis(1)[span + 2] ==
                        prepared_data.position_axis(1)[span] + 1 &&
                    prepared_data.position_axis(2)[span + 1] ==
                        prepared_data.position_axis(2)[span] + 1,
                "image frontend MRoPE positions are incorrect");
        }
    }
    const std::span<const std::uint16_t> image_patches =
        prepared_data.media_payloads.size() == 1 && prepared_data.media_payloads.front()
            ? prepared_data.media_payloads.front()->span()
            : std::span<const std::uint16_t>{};
    failures += check(
        image_patches.size() == 16 * 1536 && prepared_data.prepare.raw_patches == 16 &&
            prepared_data.prepare.vision_tokens == 4 && prepared_data.identity.reusable &&
            prepared_data.identity.rewrite_checkpoint &&
            prepared_data.identity.rewrite_checkpoint->kind ==
                ninfer::models::qwen3_5::RewriteCheckpointKind::TurnClosure &&
            prepared_data.identity.rewrite_checkpoint->frontier < prepared_data.token_ids.size(),
        "image frontend did not own the expected patch payload and identity");
    if (!prepared_data.vision_items.empty() &&
        !prepared_data.vision_items.front().token_spans.empty()) {
        const auto span            = prepared_data.vision_items.front().token_spans.front();
        const auto explicit_marker = std::find_if(
            prepared_data.context_cache.opportunities.begin(),
            prepared_data.context_cache.opportunities.end(), [](const auto& opportunity) {
                return ninfer::has_shared_candidate_evidence(
                    opportunity.evidence, ninfer::SharedCandidateEvidence::ExplicitBoundary);
            });
        failures += check(explicit_marker != prepared_data.context_cache.opportunities.end() &&
                              explicit_marker->frontier >= span.begin + span.count &&
                              explicit_marker->frontier < prepared_data.token_ids.size(),
                          "media expansion did not remap the following message cache boundary");
    }
    if (image_patches.size() == 16 * 1536) {
        failures += check(image_patches[0] == bf16_bits(-1.0F) &&
                              image_patches[1] == bf16_bits(1.0F / 127.5F - 1.0F) &&
                              image_patches[256] == bf16_bits(-1.0F) &&
                              image_patches[1536] == bf16_bits(16.0F / 127.5F - 1.0F),
                          "image frontend patch normalization/order is incorrect");
    }
    return failures;
}

int test_template_media_contract() {
    int failures = 0;
    for (const char* source : {"<|image_pad|>", "<|vision_start|><|image_pad|><|vision_end|>"}) {
        failures += check(throws_invalid_argument([&] {
                              (void)fi::CompiledChatTemplate::resolve(source).render(
                                  {chat_message(ninfer::ChatRole::User, "hello")});
                          }),
                          "invalid template-authored media controls were accepted");
    }
    const auto missing =
        make_frontend(resources("{% for m in messages %}{{ m.role }}{% endfor %}"));
    failures += check(throws_invalid_argument([&] { (void)missing.prepare(image_input()); }),
                      "a template that omits an input image was accepted");
    const auto wrong_type = make_frontend(resources("<|vision_start|><|video_pad|><|vision_end|>"));
    failures += check(throws_invalid_argument([&] { (void)wrong_type.prepare(image_input()); }),
                      "template media type mismatch was accepted");
    const auto frontend = make_frontend(resources());
    auto input          = image_input();
    const ninfer::MessagePart quoted{
        .text = "quoted <|vision_start|><|image_pad|><|vision_end|> <|video_pad|>"};
    input.messages.front().parts.insert(input.messages.front().parts.begin(), quoted);
    input.messages.front().parts.push_back(quoted);
    const auto prepared = frontend.prepare(input);
    const auto& data    = FrontendFactory::inspect(prepared);
    failures +=
        check(data.vision_items.size() == 1 && data.prepare.vision_tokens == 4 &&
                  std::count(data.token_ids.begin(), data.token_ids.end(), 248056) == 4 &&
                  std::count(data.token_ids.begin(), data.token_ids.end(), 248053) == 1 &&
                  std::count(data.token_ids.begin(), data.token_ids.end(), 248054) == 1 &&
                  std::count(data.token_ids.begin(), data.token_ids.end(), 248057) == 0 &&
                  frontend.count_tokens(input) == data.token_ids.size(),
              "literal media markers interfered with real image expansion or token counting");
    return failures;
}

int test_image_resize_rejection_policy() {
    FrontendResources owned = resources();
    owned.preprocessor_config_json =
        R"({"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"shortest_edge":4096,"longest_edge":1048576}})";
    const Frontend frontend = make_frontend(owned);

    ninfer::PromptInput small = image_input();
    small.messages[0].parts[0].media.image_resize_policy =
        ninfer::ImageResizePolicy::RejectOversized;
    int failures = check(frontend.count_tokens(std::move(small)) != 0,
                         "oversized_image=error rejected an image that needed no downsize");

    ninfer::PromptInput oversized =
        image_text_input(block_ppm(2048, 1024, 127), {}, "oversized.ppm");
    oversized.messages[0].parts[0].media.image_resize_policy =
        ninfer::ImageResizePolicy::RejectOversized;
    try {
        (void)frontend.count_tokens(std::move(oversized));
        failures += check(false, "oversized_image=error allowed a required Vision downsize");
    } catch (const ninfer::RequestError& error) {
        failures += check(error.kind() == ninfer::RequestErrorKind::InvalidMedia,
                          "oversized_image=error used the wrong request-error classification");
    }
    return failures;
}

int test_explicit_leading_instruction_cache_boundary() {
    const Frontend frontend           = make_frontend(resources(), false);
    constexpr std::string_view stable = "stable cache section.";
    ninfer::ChatMessage system;
    system.role = ninfer::ChatRole::System;
    system.parts.push_back(ninfer::MessagePart{
        .kind = ninfer::MessagePartKind::Text, .text = std::string(stable), .media = {}});
    system.parts.push_back(ninfer::MessagePart{
        .kind = ninfer::MessagePartKind::Text, .text = "\ndynamic working directory", .media = {}});
    ninfer::ChatMessage user;
    user.role = ninfer::ChatRole::User;
    user.parts.push_back(ninfer::MessagePart{
        .kind = ninfer::MessagePartKind::Text, .text = "question", .media = {}});

    ninfer::PromptInput input;
    input.messages.push_back(std::move(system));
    input.messages.push_back(std::move(user));
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"inspect","parameters":{"type":"object"}}})");
    input.context_cache.markers.push_back(ninfer::PromptCacheMarker{
        .kind                      = ninfer::PromptCacheMarkerKind::SharedStablePrefix,
        .location                  = ninfer::PromptCacheMarkerLocation::LeadingInstructionBoundary,
        .leading_instruction_bytes = static_cast<std::uint32_t>(stable.size()),
    });

    const auto prepared        = frontend.prepare(std::move(input));
    const auto& data           = FrontendFactory::inspect(prepared);
    const auto explicit_marker = std::find_if(
        data.context_cache.opportunities.begin(), data.context_cache.opportunities.end(),
        [](const auto& opportunity) {
            return ninfer::has_shared_candidate_evidence(
                opportunity.evidence, ninfer::SharedCandidateEvidence::ExplicitBoundary);
        });
    return check(explicit_marker != data.context_cache.opportunities.end() &&
                     explicit_marker->kind == ninfer::PromptCacheMarkerKind::SharedStablePrefix &&
                     explicit_marker->frontier != 0 &&
                     explicit_marker->frontier < data.token_ids.size(),
                 "explicit leading-system cache boundary was lost or shadowed by the automatic "
                 "full-system marker");
}

// OpenAI requests carry an automatic candidate at the end of the last message; the Engine adds
// its structural candidates beside it, and a candidate at the prompt end only when the request
// has no automatic one.
int test_engine_candidates_beside_protocol_automatic() {
    const Frontend frontend = make_frontend(resources(), false);

    const auto message = [](ninfer::ChatRole role, std::string text) {
        ninfer::ChatMessage result;
        result.role = role;
        result.parts.push_back(ninfer::MessagePart{
            .kind = ninfer::MessagePartKind::Text, .text = std::move(text), .media = {}});
        return result;
    };
    const auto request = [&](bool instructions, bool automatic) {
        ninfer::PromptInput input;
        if (instructions) {
            input.messages.push_back(message(ninfer::ChatRole::System, "stable instructions"));
            input.options.tool_jsons.push_back(
                R"({"type":"function","function":{"name":"inspect","parameters":{"type":"object"}}})");
        }
        input.messages.push_back(message(ninfer::ChatRole::User, "question"));
        if (automatic) {
            input.context_cache.markers.push_back(ninfer::PromptCacheMarker{
                .after_message_count      = static_cast<std::uint32_t>(input.messages.size()),
                .kind                     = ninfer::PromptCacheMarkerKind::SharedStablePrefix,
                .evidence                 = ninfer::SharedCandidateEvidence::DefaultAutomatic,
                .location                 = ninfer::PromptCacheMarkerLocation::MessagePartBoundary,
                .after_message_part_count = 1,
            });
        }
        input.context_cache.allow_engine_automatic_shared_prefixes = true;
        return frontend.prepare(std::move(input));
    };
    const auto count = [](const auto& data, ninfer::SharedCandidateEvidence evidence) {
        return std::count_if(data.context_cache.opportunities.begin(),
                             data.context_cache.opportunities.end(), [&](const auto& opportunity) {
                                 return ninfer::has_shared_candidate_evidence(opportunity.evidence,
                                                                              evidence);
                             });
    };
    const auto at_prompt_end = [](const auto& data) {
        return std::count_if(
            data.context_cache.opportunities.begin(), data.context_cache.opportunities.end(),
            [&](const auto& opportunity) { return opportunity.frontier == data.token_ids.size(); });
    };

    int failures = 0;
    {
        const auto prepared = request(false, true);
        const auto& data    = FrontendFactory::inspect(prepared);
        failures += check(count(data, ninfer::SharedCandidateEvidence::DefaultAutomatic) == 1 &&
                              count(data, ninfer::SharedCandidateEvidence::EngineObserved) == 0 &&
                              at_prompt_end(data) == 0,
                          "a request with an automatic candidate also got one at the prompt end");
    }
    {
        const auto prepared = request(true, true);
        const auto& data    = FrontendFactory::inspect(prepared);
        failures += check(count(data, ninfer::SharedCandidateEvidence::EngineStructural) >= 1 &&
                              count(data, ninfer::SharedCandidateEvidence::EngineObserved) == 0 &&
                              at_prompt_end(data) == 0,
                          "the structural candidates beside an automatic one changed");
    }
    {
        const auto prepared = request(false, false);
        const auto& data    = FrontendFactory::inspect(prepared);
        failures += check(count(data, ninfer::SharedCandidateEvidence::EngineObserved) == 1 &&
                              at_prompt_end(data) == 1,
                          "a request without an automatic candidate lost the prompt-end one");
    }
    return failures;
}

// Layered instructions in the Qwen4 format: the request below as separate system messages
// (base, rules, workspace), a user question with its automatic candidate, and one tool.
struct LayeredRequest {
    std::vector<std::string> system;
    std::vector<std::string> user_parts{"question"};
    std::vector<std::size_t> declared_system_ends;
    std::optional<std::size_t> user_breakpoint_part;
};

const ninfer::models::qwen3_5::PreparedPromptData&
prepare_layered(const Frontend& frontend, ninfer::models::qwen3_5::PreparedPrompt& storage,
                const LayeredRequest& request) {
    const auto message = [](ninfer::ChatRole role, const std::vector<std::string>& parts) {
        ninfer::ChatMessage result;
        result.role = role;
        for (const std::string& text : parts) {
            result.parts.push_back(ninfer::MessagePart{
                .kind = ninfer::MessagePartKind::Text, .text = text, .media = {}});
        }
        return result;
    };
    ninfer::PromptInput input;
    for (const std::string& text : request.system) {
        input.messages.push_back(message(ninfer::ChatRole::System, {text}));
    }
    input.messages.push_back(message(ninfer::ChatRole::User, request.user_parts));
    for (const std::size_t index : request.declared_system_ends) {
        input.context_cache.markers.push_back(
            index == 0
                ? ninfer::PromptCacheMarker{.kind =
                                                ninfer::PromptCacheMarkerKind::SharedStablePrefix,
                                            .evidence =
                                                ninfer::SharedCandidateEvidence::ExplicitBoundary,
                                            .location = ninfer::PromptCacheMarkerLocation::
                                                LeadingInstructionBoundary,
                                            .leading_instruction_bytes = static_cast<std::uint32_t>(
                                                request.system.front().size())}
                : ninfer::PromptCacheMarker{
                      .after_message_count = static_cast<std::uint32_t>(index + 1U),
                      .kind                = ninfer::PromptCacheMarkerKind::SharedStablePrefix,
                      .evidence            = ninfer::SharedCandidateEvidence::ExplicitBoundary,
                      .location            = ninfer::PromptCacheMarkerLocation::MessagePartBoundary,
                      .after_message_part_count = 1});
    }
    const auto user_count = static_cast<std::uint32_t>(input.messages.size());
    if (request.user_breakpoint_part) {
        input.context_cache.markers.push_back(ninfer::PromptCacheMarker{
            .after_message_count = user_count,
            .kind                = ninfer::PromptCacheMarkerKind::SharedStablePrefix,
            .evidence            = ninfer::SharedCandidateEvidence::ExplicitBoundary,
            .location            = ninfer::PromptCacheMarkerLocation::MessagePartBoundary,
            .after_message_part_count =
                static_cast<std::uint32_t>(*request.user_breakpoint_part + 1U),
        });
    }
    input.context_cache.markers.push_back(ninfer::PromptCacheMarker{
        .after_message_count      = user_count,
        .kind                     = ninfer::PromptCacheMarkerKind::SharedStablePrefix,
        .evidence                 = ninfer::SharedCandidateEvidence::DefaultAutomatic,
        .location                 = ninfer::PromptCacheMarkerLocation::MessagePartBoundary,
        .after_message_part_count = static_cast<std::uint32_t>(request.user_parts.size()),
    });
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"inspect","parameters":{"type":"object"}}})");
    input.context_cache.allow_engine_automatic_shared_prefixes = true;
    storage                                                    = frontend.prepare(std::move(input));
    return FrontendFactory::inspect(storage);
}

std::vector<std::uint32_t> frontiers_with(const ninfer::models::qwen3_5::PreparedPromptData& data,
                                          ninfer::SharedCandidateEvidence evidence) {
    std::vector<std::uint32_t> out;
    for (const auto& opportunity : data.context_cache.opportunities) {
        if (ninfer::has_shared_candidate_evidence(opportunity.evidence, evidence)) {
            out.push_back(opportunity.frontier);
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

// Each leading system message ends on an Engine candidate (besides the tools), so a request that
// keeps the first layers and changes the next ones can resume after the last one it shares.
int test_engine_candidate_after_each_leading_message() {
    const Frontend frontend = make_frontend(resources(qwen4_template_source()), false);
    ninfer::models::qwen3_5::PreparedPrompt storage;
    const auto& data      = prepare_layered(frontend, storage,
                                            LayeredRequest{.system = {"base", "rules", "workspace"}});
    const auto structural = frontiers_with(data, ninfer::SharedCandidateEvidence::EngineStructural);
    return check(structural.size() == 4 &&
                     std::adjacent_find(structural.begin(), structural.end()) == structural.end(),
                 "the leading system messages did not each end on an Engine candidate");
}

// A system message before the last whose end the client declared keeps only the declared candidate
// there.
int test_declared_message_end_has_no_engine_candidate() {
    const Frontend frontend = make_frontend(resources(qwen4_template_source()), false);
    ninfer::models::qwen3_5::PreparedPrompt plain_storage;
    const auto& plain = prepare_layered(frontend, plain_storage,
                                        LayeredRequest{.system = {"base", "rules", "workspace"}});
    const auto all    = frontiers_with(plain, ninfer::SharedCandidateEvidence::EngineStructural);
    ninfer::models::qwen3_5::PreparedPrompt declared_storage;
    const auto& declared = prepare_layered(
        frontend, declared_storage,
        LayeredRequest{.system = {"base", "rules", "workspace"}, .declared_system_ends = {0, 1}});
    const auto structural =
        frontiers_with(declared, ninfer::SharedCandidateEvidence::EngineStructural);
    const auto explicit_points =
        frontiers_with(declared, ninfer::SharedCandidateEvidence::ExplicitBoundary);
    // Tool end, then the ends of base, rules and workspace.
    return check(all.size() == 4 && explicit_points.size() == 2 &&
                     structural == std::vector<std::uint32_t>{all[0], all[3]},
                 "a declared message end also got an Engine candidate");
}

// One system message whose text end the client declared: the end of the message stays an Engine
// candidate beside the declared point, which sits before the message's closing tokens.
int test_declared_single_system_keeps_its_engine_candidate() {
    const Frontend frontend = make_frontend(resources(qwen4_template_source()), false);
    ninfer::models::qwen3_5::PreparedPrompt plain_storage;
    const auto& plain =
        prepare_layered(frontend, plain_storage, LayeredRequest{.system = {"base"}});
    const auto plain_structural =
        frontiers_with(plain, ninfer::SharedCandidateEvidence::EngineStructural);
    ninfer::models::qwen3_5::PreparedPrompt declared_storage;
    const auto& declared =
        prepare_layered(frontend, declared_storage,
                        LayeredRequest{.system = {"base"}, .declared_system_ends = {0}});
    const auto structural =
        frontiers_with(declared, ninfer::SharedCandidateEvidence::EngineStructural);
    const auto explicit_points =
        frontiers_with(declared, ninfer::SharedCandidateEvidence::ExplicitBoundary);
    // Tool end and the end of the system message.
    return check(plain_structural.size() == 2 && structural == plain_structural &&
                     explicit_points.size() == 1 && explicit_points.front() < structural.back(),
                 "a declared single system message lost its Engine candidate");
}

// A breakpoint before the last part of the user message stays where the client put it.
int test_breakpoint_inside_a_message_stays_there() {
    const Frontend frontend = make_frontend(resources(qwen4_template_source()), false);
    ninfer::models::qwen3_5::PreparedPrompt storage;
    const auto& data = prepare_layered(frontend, storage,
                                       LayeredRequest{.system     = {"base"},
                                                      .user_parts = {"rules\n\n", "question"},
                                                      .user_breakpoint_part = 0});
    const auto explicit_points =
        frontiers_with(data, ninfer::SharedCandidateEvidence::ExplicitBoundary);
    const auto automatic  = frontiers_with(data, ninfer::SharedCandidateEvidence::DefaultAutomatic);
    const auto& frontiers = data.identity.rewrite_execution_frontiers;
    return check(explicit_points.size() == 1 && automatic.size() == 1 &&
                     explicit_points.front() < automatic.front() &&
                     std::find(frontiers.begin(), frontiers.end(), explicit_points.front()) !=
                         frontiers.end(),
                 "a breakpoint inside the user message moved to the end of the turn");
}

// The request an Anthropic agent loop sends after a tool call, as the Messages adapter gives it to
// the Engine: no Engine candidates, a breakpoint on the tool result (a message of its own), one on
// the layered text before the question in the same user message, and the request-level one on the
// question. The breakpoint before the question stays at the end of the layered text, as Anthropic
// caches the prefix up to the marked block; the other two meet at the end of the turn.
int test_anthropic_breakpoint_inside_a_message_stays_there() {
    const Frontend frontend = make_frontend(resources(qwen4_template_source()), false);
    const auto message      = [](ninfer::ChatRole role, const std::vector<std::string>& parts) {
        ninfer::ChatMessage result;
        result.role = role;
        for (const std::string& text : parts) {
            result.parts.push_back(ninfer::MessagePart{
                     .kind = ninfer::MessagePartKind::Text, .text = text, .media = {}});
        }
        return result;
    };
    const auto marker = [](ninfer::PromptCacheMarkerLocation location,
                           ninfer::SharedCandidateEvidence evidence, std::uint32_t after_message,
                           std::uint32_t after_part) {
        return ninfer::PromptCacheMarker{.after_message_count = after_message,
                                         .kind = ninfer::PromptCacheMarkerKind::SharedStablePrefix,
                                         .evidence                 = evidence,
                                         .location                 = location,
                                         .after_message_part_count = after_part};
    };
    ninfer::PromptInput input;
    input.messages.push_back(message(ninfer::ChatRole::System, {"base"}));
    input.messages.push_back(message(ninfer::ChatRole::User, {"task"}));
    ninfer::ChatMessage call = message(ninfer::ChatRole::Assistant, {});
    call.tool_calls.push_back(
        ninfer::ToolCall{.id = "toolu_a", .name = "inspect", .arguments_json = "{}"});
    input.messages.push_back(std::move(call));
    ninfer::ChatMessage result = message(ninfer::ChatRole::Tool, {"result"});
    result.tool_call_id        = "toolu_a";
    input.messages.push_back(std::move(result));
    input.messages.push_back(message(ninfer::ChatRole::User, {"layers\n\n", "question"}));
    input.context_cache.markers = {
        marker(ninfer::PromptCacheMarkerLocation::MessageBoundary,
               ninfer::SharedCandidateEvidence::ExplicitBoundary, 4, 0),
        marker(ninfer::PromptCacheMarkerLocation::MessagePartBoundary,
               ninfer::SharedCandidateEvidence::ExplicitBoundary, 5, 1),
        marker(ninfer::PromptCacheMarkerLocation::MessagePartBoundary,
               ninfer::SharedCandidateEvidence::RequestedAutomatic, 5, 2),
    };
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"inspect","parameters":{"type":"object"}}})");
    input.context_cache.allow_engine_automatic_shared_prefixes = false;
    ninfer::models::qwen3_5::PreparedPrompt storage            = frontend.prepare(std::move(input));
    const auto& data                                           = FrontendFactory::inspect(storage);
    const auto explicit_points =
        frontiers_with(data, ninfer::SharedCandidateEvidence::ExplicitBoundary);
    const auto automatic =
        frontiers_with(data, ninfer::SharedCandidateEvidence::RequestedAutomatic);
    const auto& frontiers = data.identity.rewrite_execution_frontiers;
    return check(data.context_cache.opportunities.size() == 2 && explicit_points.size() == 2 &&
                     automatic.size() == 1 && explicit_points.back() == automatic.front() &&
                     explicit_points.front() < automatic.front() &&
                     std::find(frontiers.begin(), frontiers.end(), explicit_points.front()) !=
                         frontiers.end(),
                 "an Anthropic breakpoint inside the user message moved to the end of the turn");
}

// The request of an agent harness that rewrites the system message at the end of every step, with a
// turn anchor (--turn-anchors) before that message, and the next step's request: the history up to
// that message, the reply, the tool result and a new system message. Beside them, the request whose
// answer is the last reply, and the same conversation without the system message at the end (a
// client that only appends: the anchor goes before the tool result).
struct TurnAnchorBranch {
    std::vector<std::uint32_t> anchors;        // the first request's private anchors
    std::vector<std::uint32_t> frontiers;      // its rewrite execution frontiers
    std::uint32_t shared       = 0;            // tokens the next request shares with it
    std::uint32_t reply_header = 0;            // turn closure of the request before the last reply
    std::vector<std::uint32_t> append_anchors; // the anchors of the conversation that appends
};

TurnAnchorBranch prepare_turn_anchor_branch(bool prefill_splits_at_rewrite_frontiers) {
    ninfer::models::qwen3_5::FrontendOptions options;
    options.vision_enabled                      = false;
    options.max_context                         = std::numeric_limits<std::uint32_t>::max();
    options.prefill_splits_at_rewrite_frontiers = prefill_splits_at_rewrite_frontiers;
    const Frontend frontend = make_frontend(resources(qwen4_template_source()), options);
    const auto message      = [](ninfer::ChatRole role, std::string text) {
        ninfer::ChatMessage result;
        result.role = role;
        result.parts.push_back(ninfer::MessagePart{
                 .kind = ninfer::MessagePartKind::Text, .text = std::move(text), .media = {}});
        return result;
    };
    const auto step = [&](std::vector<ninfer::ChatMessage>& messages, const std::string& id) {
        ninfer::ChatMessage call = message(ninfer::ChatRole::Assistant, "y");
        call.reasoning_content   = "r";
        call.tool_calls.push_back(
            ninfer::ToolCall{.id = id, .name = "inspect", .arguments_json = "{}"});
        messages.push_back(std::move(call));
        ninfer::ChatMessage result = message(ninfer::ChatRole::Tool, "result " + id);
        result.tool_call_id        = id;
        messages.push_back(std::move(result));
    };
    const auto prepare = [&](std::vector<ninfer::ChatMessage> messages,
                             std::optional<std::string> memory, bool anchor) {
        ninfer::PromptInput input;
        input.messages = std::move(messages);
        if (memory) { input.messages.push_back(message(ninfer::ChatRole::System, *memory)); }
        input.options.tool_jsons.push_back(
            R"({"type":"function","function":{"name":"inspect","parameters":{"type":"object"}}})");
        if (anchor) {
            input.context_cache.markers.push_back(ninfer::PromptCacheMarker{
                .after_message_count = static_cast<std::uint32_t>(input.messages.size() - 1),
                .kind                = ninfer::PromptCacheMarkerKind::PrivateLongAnchor,
                .evidence            = ninfer::SharedCandidateEvidence::None,
                .location            = ninfer::PromptCacheMarkerLocation::MessageBoundary,
            });
        }
        return frontend.prepare(std::move(input));
    };
    std::vector<ninfer::ChatMessage> history = {message(ninfer::ChatRole::System, "base"),
                                                message(ninfer::ChatRole::User, "task")};
    const auto before_reply                  = prepare(history, std::nullopt, false);
    step(history, "a");
    const auto appended                           = prepare(history, std::nullopt, true);
    std::vector<ninfer::ChatMessage> next_history = history;
    step(next_history, "b");
    const auto current  = prepare(std::move(history), "memory one", true);
    const auto next     = prepare(std::move(next_history), "memory two", false);
    const auto ids      = current.token_ids();
    const auto next_ids = next.token_ids();
    TurnAnchorBranch branch;
    while (branch.shared < ids.size() && branch.shared < next_ids.size() &&
           ids[branch.shared] == next_ids[branch.shared]) {
        ++branch.shared;
    }
    const auto anchors = [](const ninfer::models::qwen3_5::PreparedPrompt& prompt) {
        std::vector<std::uint32_t> out;
        for (const auto& opportunity :
             FrontendFactory::inspect(prompt).context_cache.opportunities) {
            if (opportunity.kind == ninfer::PromptCacheMarkerKind::PrivateLongAnchor) {
                out.push_back(opportunity.frontier);
            }
        }
        return out;
    };
    branch.frontiers      = FrontendFactory::inspect(current).identity.rewrite_execution_frontiers;
    branch.anchors        = anchors(current);
    branch.append_anchors = anchors(appended);
    const auto& closure   = FrontendFactory::inspect(before_reply).identity.rewrite_checkpoint;
    branch.reply_header   = closure ? closure->frontier : 0U;
    return branch;
}

// Where the prefill splits at every execution frontier, the anchor stands on the header of the last
// reply before its boundary, where the turn before the branch closed: the next request still
// shares it (not the generation prompt after the branch), and a request that only appends resumes
// at that very frontier, so its anchor is no capture of its own.
int test_turn_anchor_stays_before_the_branch() {
    const TurnAnchorBranch branch = prepare_turn_anchor_branch(true);
    return check(branch.reply_header != 0 && branch.reply_header <= branch.shared &&
                     branch.anchors == std::vector<std::uint32_t>{branch.reply_header} &&
                     branch.append_anchors == branch.anchors,
                 "a turn anchor left the header of the last reply before the branch");
}

// Where the prefill splits at captures only (routed experts), no frontier keeps a resumed prefill
// on the cold passes: the anchor keeps the boundary before the replaced message (the next request
// shares its <|im_start|>), and it is no frontier of the request, whose identity stays the one
// later requests have.
int test_turn_anchor_keeps_its_boundary_where_frontiers_do_not_split() {
    const TurnAnchorBranch branch = prepare_turn_anchor_branch(false);
    return check(branch.anchors.size() == 1 && branch.anchors.front() + 1 == branch.shared &&
                     std::find(branch.frontiers.begin(), branch.frontiers.end(),
                               branch.anchors.front()) == branch.frontiers.end(),
                 "a turn anchor left the boundary before the replaced message without frontier "
                 "splits");
}

// Where the prefill splits at every execution frontier, a turn anchor with no reply before its
// boundary (the first request of a harness that ends each step with a system message) has no turn
// closure to stand on: the request carries no anchor, also under a template that renders its own
// system preamble for zero messages, as the Qwen4 template does.
int test_turn_anchor_without_a_reply_is_dropped() {
    ninfer::models::qwen3_5::FrontendOptions options;
    options.vision_enabled                      = false;
    options.max_context                         = std::numeric_limits<std::uint32_t>::max();
    options.prefill_splits_at_rewrite_frontiers = true;
    const Frontend frontend = make_frontend(resources(qwen4_template_source()), options);
    const auto message      = [](ninfer::ChatRole role, std::string text) {
        ninfer::ChatMessage result;
        result.role = role;
        result.parts.push_back(ninfer::MessagePart{
                 .kind = ninfer::MessagePartKind::Text, .text = std::move(text), .media = {}});
        return result;
    };
    ninfer::PromptInput input;
    input.messages = {message(ninfer::ChatRole::System, "base"),
                      message(ninfer::ChatRole::User, "task"),
                      message(ninfer::ChatRole::System, "memory")};
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"inspect","parameters":{"type":"object"}}})");
    input.context_cache.markers.push_back(ninfer::PromptCacheMarker{
        .after_message_count = 2,
        .kind                = ninfer::PromptCacheMarkerKind::PrivateLongAnchor,
        .evidence            = ninfer::SharedCandidateEvidence::None,
        .location            = ninfer::PromptCacheMarkerLocation::MessageBoundary,
    });
    const auto prepared      = frontend.prepare(std::move(input));
    const auto opportunities = FrontendFactory::inspect(prepared).context_cache.opportunities;
    const auto anchors =
        std::count_if(opportunities.begin(), opportunities.end(), [](const auto& opportunity) {
            return opportunity.kind == ninfer::PromptCacheMarkerKind::PrivateLongAnchor;
        });
    return check(anchors == 0, "a turn anchor with no reply before it was kept");
}

// Many system messages: the request keeps at most kMaximumSharedCacheCandidates shared candidates,
// the deepest messages.
int test_leading_message_candidates_stay_within_the_bound() {
    const Frontend frontend = make_frontend(resources(qwen4_template_source()), false);
    ninfer::models::qwen3_5::PreparedPrompt storage;
    const auto& data = prepare_layered(
        frontend, storage,
        LayeredRequest{.system = {"one", "two", "three", "four", "five", "six", "seven", "eight"}});
    const auto shared = std::count_if(
        data.context_cache.opportunities.begin(), data.context_cache.opportunities.end(),
        [](const auto& opportunity) {
            return opportunity.kind == ninfer::PromptCacheMarkerKind::SharedStablePrefix;
        });
    const auto structural = frontiers_with(data, ninfer::SharedCandidateEvidence::EngineStructural);
    const auto automatic  = frontiers_with(data, ninfer::SharedCandidateEvidence::DefaultAutomatic);
    return check(static_cast<std::size_t>(shared) == ninfer::kMaximumSharedCacheCandidates &&
                     structural.size() == ninfer::kMaximumSharedCacheCandidates - 1 &&
                     automatic.size() == 1,
                 "eight system messages did not fill the shared candidates up to the bound");
}

int test_media_admission_uses_aggregate_resources(const Frontend& frontend) {
    constexpr std::size_t kMediaItems     = 17;
    const std::vector<std::uint8_t> bytes = gradient_ppm();
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    for (std::size_t index = 0; index < kMediaItems; ++index) {
        ninfer::OwnedMedia media;
        media.kind        = ninfer::MediaKind::Image;
        media.bytes       = bytes;
        media.media_type  = "image/x-portable-pixmap";
        media.source_name = "aggregate-" + std::to_string(index) + ".ppm";
        message.parts.push_back(ninfer::MessagePart{
            .kind = ninfer::MessagePartKind::Media, .text = {}, .media = std::move(media)});
    }
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    const auto prepared = frontend.prepare(std::move(input));
    const auto& data    = FrontendFactory::inspect(prepared);
    int failures        = check(data.prepare.media_items == kMediaItems &&
                                    data.prepare.media_bytes == kMediaItems * bytes.size() &&
                                    data.prepare.raw_patches == kMediaItems * 16 &&
                                    data.prepare.vision_tokens == kMediaItems * 4 &&
                                    data.vision_items.size() == kMediaItems,
                                "frontend retained an item-count admission limit");

    fi::ProcessorOptions options;
    options.max_encoded_media_bytes = bytes.size() * 2 - 1;
    auto cache = std::make_shared<vision::MediaPreprocessCache>(ninfer::kDefaultMediaCacheBytes,
                                                                ninfer::kDefaultMediaLiveBytes);
    fi::Processor processor(fixture_tokenizer(), thinking_toggle_template(), options,
                            std::move(cache));
    fi::ChatMessage internal_message;
    internal_message.role = ninfer::ChatRole::User;
    for (std::size_t index = 0; index < 2; ++index) {
        internal_message.parts.push_back(
            fi::ChatPart::image(fi::MediaData{.bytes       = bytes,
                                              .media_type  = "image/x-portable-pixmap",
                                              .source_name = "byte-budget.ppm"}));
    }
    failures += check(throws_processor_budget([&] {
                          (void)processor.process(std::vector<fi::ChatMessage>{internal_message});
                      }),
                      "processor did not enforce the aggregate encoded-media byte budget");
    return failures;
}

int test_multimodal_prompt_over_removed_32k_cap(const Frontend& frontend) {
    const std::string long_text(40'000, 'x');
    const ninfer::MediaCacheSummary before_count = frontend.media_cache_summary();
    const std::uint32_t counted =
        frontend.count_tokens(image_text_input(gradient_ppm(), long_text, "long-context.ppm"));
    const ninfer::MediaCacheSummary after_count = frontend.media_cache_summary();
    const auto prepared =
        frontend.prepare(image_text_input(gradient_ppm(), long_text, "long-context.ppm"));
    const auto& data = FrontendFactory::inspect(prepared);

    int failures = check(counted > 32'768 && data.token_ids.size() == counted,
                         "multimodal prompt retained the removed 32K frontend token cap");
    failures += check(after_count.entries == before_count.entries &&
                          after_count.live_bytes == before_count.live_bytes &&
                          after_count.hits == before_count.hits &&
                          after_count.misses == before_count.misses,
                      "multimodal token counting mutated the prepared-media cache");
    failures += check(data.has_media() && data.vision_items.size() == 1,
                      "long multimodal prompt lost its Vision item");
    return failures;
}

template <class Callable>
bool throws_media_budget(Callable&& callable) {
    try {
        callable();
    } catch (const ninfer::RequestError& error) {
        return error.kind() == ninfer::RequestErrorKind::MediaBudgetExceeded;
    }
    return false;
}

int test_prompt_vision_ceiling_is_configurable(const FrontendResources& owned) {
    // gradient_ppm() is 4 merged tokens: 16 images fill a 64-token ceiling, 17 exceed it.
    const auto images = [](std::size_t count, const std::vector<std::uint8_t>& bytes) {
        ninfer::ChatMessage message;
        message.role = ninfer::ChatRole::User;
        for (std::size_t index = 0; index < count; ++index) {
            ninfer::OwnedMedia media;
            media.kind        = ninfer::MediaKind::Image;
            media.bytes       = bytes;
            media.media_type  = "image/x-portable-pixmap";
            media.source_name = "ceiling-" + std::to_string(index) + ".ppm";
            message.parts.push_back(ninfer::MessagePart{
                .kind = ninfer::MessagePartKind::Media, .text = {}, .media = std::move(media)});
        }
        ninfer::PromptInput input;
        input.messages.push_back(std::move(message));
        return input;
    };
    constexpr std::uint32_t kCeiling = ninfer::kMinimumMaxVisionTokens;
    ninfer::models::qwen3_5::FrontendOptions options;
    options.vision_enabled           = true;
    options.max_context              = std::numeric_limits<std::uint32_t>::max();
    options.max_item_vision_tokens   = kCeiling;
    options.max_prompt_vision_tokens = kCeiling;
    const Frontend frontend          = make_frontend(owned, options);

    const auto prepared = frontend.prepare(images(16, gradient_ppm()));
    const auto& data    = FrontendFactory::inspect(prepared);
    int failures = check(data.prepare.vision_tokens == kCeiling && data.vision_items.size() == 16,
                         "a prompt exactly at max_prompt_vision_tokens was rejected");
    try {
        (void)frontend.prepare(images(17, gradient_ppm()));
        failures += check(false, "a prompt over max_prompt_vision_tokens was accepted");
    } catch (const ninfer::RequestError& error) {
        const std::string_view message = error.what();
        failures += check(error.kind() == ninfer::RequestErrorKind::MediaBudgetExceeded &&
                              message.find("68 merged tokens") != std::string_view::npos &&
                              message.find("--max-prompt-vision-tokens") != std::string_view::npos,
                          "a prompt over max_prompt_vision_tokens was not rejected by name");
    }

    // Above the default of 32,768: eleven 2048x1536 images (3,072 tokens each, 33,792 in all) are
    // rejected by the default ceiling and admitted by a raised one.
    ninfer::models::qwen3_5::FrontendOptions wide;
    wide.vision_enabled = true;
    wide.max_context    = std::numeric_limits<std::uint32_t>::max();
    failures +=
        check(throws_media_budget([&] {
                  (void)make_frontend(owned, wide).prepare(images(11, block_ppm(2048, 1536, 127)));
              }),
              "the default max_prompt_vision_tokens admitted 33,792 Vision tokens");
    wide.max_prompt_vision_tokens = 65'536;
    const Frontend wide_frontend  = make_frontend(owned, wide);
    const auto wide_prepared      = wide_frontend.prepare(images(11, block_ppm(2048, 1536, 127)));
    failures += check(FrontendFactory::inspect(wide_prepared).prepare.vision_tokens == 33'792,
                      "a raised max_prompt_vision_tokens did not admit the prompt");

    // One prompt's prepared patches at the ceiling (12 KiB per merged token) must fit the live
    // media memory.
    constexpr std::size_t kCeilingBytes            = std::size_t{kCeiling} * 12 * 1024;
    ninfer::models::qwen3_5::FrontendOptions tight = options;
    tight.media_live_bytes                         = kCeilingBytes;
    failures += check(!throws_invalid_argument([&] { (void)make_frontend(owned, tight); }),
                      "live media memory exactly at one prompt's ceiling was rejected");
    tight.media_live_bytes = kCeilingBytes - 1;
    try {
        (void)make_frontend(owned, tight);
        failures += check(false, "live media memory below one prompt's ceiling was accepted");
    } catch (const std::invalid_argument& error) {
        const std::string_view message = error.what();
        failures += check(message.find("--max-prompt-vision-tokens") != std::string_view::npos &&
                              message.find("--media-live-mib") != std::string_view::npos,
                          "the live media check does not name the two options");
    }
    return failures;
}

int test_attention_pairs_are_diagnostic(const Frontend& frontend) {
    constexpr std::uint64_t kRemovedAttentionPairLimit = 128ULL * 1024ULL * 1024ULL;
    const auto prepared =
        frontend.prepare(image_text_input(block_ppm(2048, 1536, 127), {}, "large-grid.ppm"));
    const auto& data = FrontendFactory::inspect(prepared);

    int failures = check(data.prepare.attention_pairs > kRemovedAttentionPairLimit,
                         "test image did not exceed the removed attention-pair threshold");
    failures += check(data.prepare.raw_patches == 12'288 && data.prepare.vision_tokens == 3'072 &&
                          data.vision_items.size() == 1,
                      "large image did not retain its expected Vision geometry");
    return failures;
}

int test_video_prepare(const Frontend& frontend) {
    ninfer::MessagePart video;
    video.kind              = ninfer::MessagePartKind::Media;
    video.media.kind        = ninfer::MediaKind::Video;
    video.media.bytes       = gradient_ppm();
    video.media.media_type  = "image/x-portable-pixmap";
    video.media.source_name = "single-frame.ppm";
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(std::move(video));
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));

    const ninfer::MediaCacheSummary before_count = frontend.media_cache_summary();
    const std::uint32_t counted                  = frontend.count_tokens(input);
    const ninfer::MediaCacheSummary after_count  = frontend.media_cache_summary();
    auto prepared                                = frontend.prepare(std::move(input));
    const auto& prepared_data                    = FrontendFactory::inspect(prepared);
    int failures = check(prepared_data.vision_items.size() == 1 && prepared_data.has_media() &&
                             prepared_data.token_ids.size() == counted,
                         "video token counting and preparation geometry diverged");
    failures += check(after_count.entries == before_count.entries &&
                          after_count.live_bytes == before_count.live_bytes &&
                          after_count.hits == before_count.hits &&
                          after_count.misses == before_count.misses,
                      "video token counting mutated the prepared-media cache");
    if (!prepared_data.vision_items.empty()) {
        const auto& item = prepared_data.vision_items.front();
        failures +=
            check(item.modality == ninfer::models::vision::Modality::Video &&
                      item.grid.temporal == 1 && item.grid.height == 4 && item.grid.width == 4 &&
                      item.patch_count == 16 && item.content_digest == kGradientDigest &&
                      item.timestamps.size() == 1 && item.timestamps.front() == 0.0 &&
                      item.token_spans.size() == 1 && item.token_spans.front().count == 4,
                  "video frontend temporal/grid/placeholder metadata is incorrect");
    }
    const std::span<const std::uint16_t> video_patches =
        prepared_data.media_payloads.size() == 1 && prepared_data.media_payloads.front()
            ? prepared_data.media_payloads.front()->span()
            : std::span<const std::uint16_t>{};
    failures += check(
        video_patches.size() == 16 * 1536 && video_patches[0] == video_patches[256] &&
            prepared_data.prepare.raw_patches == 16 && prepared_data.prepare.vision_tokens == 4 &&
            prepared_data.prepare.media_cache_misses == 1 &&
            prepared_data.prepare.media_cache_hits == 0 && prepared_data.identity.reusable,
        "video frontend did not duplicate the odd temporal frame correctly");
    return failures;
}

int test_cross_round_stop(const Frontend& frontend) {
    auto prompt = frontend.prepare_tokens({0});
    ninfer::StopPolicy stop;
    stop.strings.push_back(ninfer::StopString{.text = "STOP"});
    auto session = frontend.make_output_session(prompt, stop);

    const auto first_decision = session.preview_model(std::array<ninfer::TokenId, 1>{1}, 2,
                                                      ninfer::FinishReason::OutputLimit);
    int failures     = check(first_decision.accepted_tokens == 1 && !first_decision.finished(),
                             "cross-round stop ended before the stop string was complete");
    const auto first = session.commit_preview();
    failures += check(channel_text(first, ninfer::OutputChannel::Content) == "hello",
                      "cross-round stop did not retain the ambiguous suffix");

    const auto second_decision = session.preview_model(std::array<ninfer::TokenId, 1>{2}, 1,
                                                       ninfer::FinishReason::OutputLimit);
    failures += check(second_decision.accepted_tokens == 1 &&
                          second_decision.finish_reason == ninfer::FinishReason::StopString,
                      "cross-round stop did not select the exact terminal token prefix");
    const auto second = session.commit_preview();
    failures += check(second.empty(), "stop marker or same-token suffix leaked to output");
    failures += check(session.matched_stop_string() == std::optional<std::string>("STOP"),
                      "terminal output session lost the matched stop declaration");
    return failures;
}

int test_same_token_stop_priority(const Frontend& frontend) {
    auto prompt = frontend.prepare_tokens({0});
    ninfer::StopPolicy stop;
    stop.strings = {
        ninfer::StopString{.text = "tail", .include_in_output = true},
        ninfer::StopString{.text = "OPtail"},
        ninfer::StopString{.text = "OP", .include_in_output = true},
    };
    auto session        = frontend.make_output_session(prompt, stop);
    const auto decision = session.preview_model(std::array<ninfer::TokenId, 1>{2}, 2,
                                                ninfer::FinishReason::OutputLimit);
    int failures        = check(decision.accepted_tokens == 1 &&
                                    decision.finish_reason == ninfer::FinishReason::StopString,
                                "same-token stop strings did not select a terminal prefix");
    const auto output   = session.commit_preview();
    failures += check(output.empty(),
                      "same-token stops did not prefer the earliest byte and declaration order");
    return failures;
}

int test_terminal_flush(const Frontend& frontend) {
    auto prompt = frontend.prepare_tokens({0});
    ninfer::StopPolicy stop;
    stop.strings.push_back(ninfer::StopString{.text = "STOP"});
    auto session = frontend.make_output_session(prompt, stop);

    const auto first_decision = session.preview_model(std::array<ninfer::TokenId, 1>{1}, 2,
                                                      ninfer::FinishReason::OutputLimit);
    int failures     = check(first_decision.accepted_tokens == 1 && !first_decision.finished(),
                             "terminal flush setup unexpectedly finished");
    const auto first = session.commit_preview();
    failures += check(channel_text(first, ninfer::OutputChannel::Content) == "hello",
                      "terminal flush setup did not retain the possible stop suffix");

    const auto terminal = session.preview_terminal(ninfer::FinishReason::Cancelled);
    failures += check(terminal.accepted_tokens == 0 &&
                          terminal.finish_reason == ninfer::FinishReason::Cancelled,
                      "between-round terminal preview returned the wrong decision");
    const auto flushed = session.commit_preview();
    failures += check(channel_text(flushed, ninfer::OutputChannel::Content) == "ST",
                      "between-round terminal preview lost the pending stop suffix");
    return failures;
}

int test_structured_tool_output() {
    const Frontend frontend = make_frontend(resources());

    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = false;
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"TaskUpdate","parameters":{"type":"object","properties":{"taskId":{"type":"string"},"enabled":{"type":"boolean"},"count":{"type":"integer"}},"required":["taskId"]}}})");
    auto prompt = frontend.prepare(std::move(input));
    auto session =
        frontend.make_output_session(prompt, {}, ninfer::OutputOptions{.tool_name_max_length = 64});

    const std::string generated =
        "Calling.  \n<tool_call>\n<function=TaskUpdate>\n<parameter=taskId>\n1\n"
        "</parameter>\n<parameter=enabled>\n</parameter>\n<parameter=count>\nmany\n"
        "</parameter>\n</function>\n</tool_call>";
    const std::vector<ninfer::TokenId> tokens = fixture_tokenizer().encode(generated);
    const auto decision = session.preview_model(tokens, static_cast<std::uint32_t>(tokens.size()),
                                                ninfer::FinishReason::OutputLimit);
    int failures        = check(decision.finish_reason == ninfer::FinishReason::OutputLimit,
                                "tool output did not reach the terminal transaction");
    const auto output   = session.commit_preview();
    failures += check(channel_text(output, ninfer::OutputChannel::Content) == "Calling.",
                      "frontend did not hide the terminal tool-call suffix");
    const std::vector<ninfer::GeneratedToolCall> calls = session.take_tool_calls();
    failures += check(calls.size() == 1 && calls.front().name == "TaskUpdate",
                      "frontend did not publish the structured tool call");
    failures += check(session.tool_call_parse_diagnostics() ==
                          ninfer::ToolCallParseDiagnostics{
                              .marker_seen               = true,
                              .structured_call_count     = 1,
                              .empty_arguments_omitted   = 1,
                              .schema_mismatch_arguments = 1,
                              .fallback_reason = ninfer::ToolCallParseFallbackReason::None,
                          },
                      "frontend did not retain tool-call parse diagnostics");
    if (!calls.empty()) {
        const nlohmann::json arguments = nlohmann::json::parse(calls.front().arguments_json);
        failures += check(arguments.at("taskId").is_string() && arguments.at("taskId") == "1" &&
                              !arguments.contains("enabled") && arguments.at("count") == "many",
                          "frontend did not preserve normalized tool arguments");
    }
    return failures;
}

// The decoder learns how the output ended: a call missing its closers is repaired only after the
// model's own stop token, never when the token budget cut it short.
int test_tool_output_end() {
    const Frontend frontend = make_frontend(resources());
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = false;
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"TaskUpdate","parameters":{"type":"object","properties":{"taskId":{"type":"string"}}}}})");
    auto prompt = frontend.prepare(std::move(input));
    ninfer::StopPolicy stop;
    stop.token_ids     = {248046};
    const auto session = [&] {
        return frontend.make_output_session(prompt, stop,
                                            ninfer::OutputOptions{.tool_name_max_length = 64});
    };
    const auto encode = [](std::string_view text) {
        return fixture_tokenizer().encode(std::string(text));
    };
    const std::string open_call =
        "\n\n<tool_call>\n<function=TaskUpdate>\n<parameter=taskId>\n1\n</parameter>\n";
    int failures = 0;

    auto stopped = session();
    (void)stopped.preview_model(encode("Calling."), 1000, ninfer::FinishReason::OutputLimit);
    std::string stopped_text =
        channel_text(stopped.commit_preview(), ninfer::OutputChannel::Content);
    (void)stopped.preview_model(encode(open_call), 1000, ninfer::FinishReason::OutputLimit);
    stopped_text += channel_text(stopped.commit_preview(), ninfer::OutputChannel::Content);
    const auto stop_decision = stopped.preview_model(std::array<ninfer::TokenId, 1>{248046}, 1000,
                                                     ninfer::FinishReason::OutputLimit);
    stopped_text += channel_text(stopped.commit_preview(), ninfer::OutputChannel::Content);
    failures += check(stop_decision.finish_reason == ninfer::FinishReason::StopToken &&
                          stopped_text == "Calling." && stopped.take_tool_calls().size() == 1 &&
                          stopped.tool_call_parse_diagnostics().structural_salvage_count == 1,
                      "a call the model stopped after without closers was not repaired");

    auto cut              = session();
    const auto cut_tokens = encode("Calling." + open_call);
    const auto cut_decision =
        cut.preview_model(cut_tokens, static_cast<std::uint32_t>(cut_tokens.size()),
                          ninfer::FinishReason::OutputLimit);
    const std::string cut_text = channel_text(cut.commit_preview(), ninfer::OutputChannel::Content);
    failures += check(cut_decision.finish_reason == ninfer::FinishReason::OutputLimit &&
                          cut_text == "Calling." + open_call && cut.take_tool_calls().empty() &&
                          cut.tool_call_parse_diagnostics().fallback_reason ==
                              ninfer::ToolCallParseFallbackReason::MalformedStructure,
                      ("a call cut by the token budget became structured: " + cut_text).c_str());

    return failures;
}

// Trailing prose kept beside a call follows the content published in earlier rounds with the
// model's separator: never duplicated, lost or welded onto it.
int test_streamed_trailing_prose() {
    const Frontend frontend = make_frontend(resources());
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = false;
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"TaskUpdate","parameters":{"type":"object","properties":{"taskId":{"type":"string"}}}}})");
    auto prompt = frontend.prepare(std::move(input));
    ninfer::StopPolicy stop;
    stop.token_ids     = {248046};
    const auto session = [&] {
        return frontend.make_output_session(prompt, stop,
                                            ninfer::OutputOptions{.tool_name_max_length = 64});
    };
    const auto encode = [](std::string_view text) {
        return fixture_tokenizer().encode(std::string(text));
    };
    const std::string open_call =
        "\n\n<tool_call>\n<function=TaskUpdate>\n<parameter=taskId>\n1\n</parameter>\n";
    int failures  = 0;
    auto trailing = session();
    (void)trailing.preview_model(encode("Let me check."), 1000, ninfer::FinishReason::OutputLimit);
    std::string trailing_text =
        channel_text(trailing.commit_preview(), ninfer::OutputChannel::Content);
    (void)trailing.preview_model(encode(open_call + "</function>\n</tool_call>\nextra answer"),
                                 1000, ninfer::FinishReason::OutputLimit);
    trailing_text += channel_text(trailing.commit_preview(), ninfer::OutputChannel::Content);
    (void)trailing.preview_model(std::array<ninfer::TokenId, 1>{248046}, 1000,
                                 ninfer::FinishReason::OutputLimit);
    trailing_text += channel_text(trailing.commit_preview(), ninfer::OutputChannel::Content);
    failures +=
        check(trailing_text == "Let me check.\n\nextra answer" &&
                  trailing.take_tool_calls().size() == 1 &&
                  trailing.tool_call_parse_diagnostics().trailing_content_bytes == 12,
              ("streamed trailing prose was duplicated, lost or welded: " + trailing_text).c_str());
    return failures;
}

// The Qwen4 chat format: recognized from the template, rendered by it, and read back from the
// model's output with the compact reasoning layout. Output cases are those of llama.cpp's
// tests/test-chat.cpp for the same template (PR #33626).
int test_qwen4_chat_format() {
    int failures = 0;
    failures += check(fi::CompiledChatTemplate::resolve(qwen4_template_source()).format() ==
                          ninfer::models::qwen3_5::ChatFormat::Qwen4,
                      "the Qwen4 template was not recognized as the Qwen4 chat format");
    failures +=
        check(thinking_toggle_template().format() == ninfer::models::qwen3_5::ChatFormat::Qwen3_5 &&
                  fi::CompiledChatTemplate::resolve(reasoning_effort_template_source()).format() ==
                      ninfer::models::qwen3_5::ChatFormat::Qwen3_5,
              "a Qwen3.x template was not recognized as the Qwen3.5 chat format");
    failures += check(fi::CompiledChatTemplate::resolve("{{ raise_exception('no') }}").format() ==
                          ninfer::models::qwen3_5::ChatFormat::Qwen3_5,
                      "a template that rejects the probes left the Qwen3.5 chat format");
    // Compact only at the generation prompt: both probes must agree.
    failures += check(
        fi::CompiledChatTemplate::resolve(
            "{%- for m in messages %}<|im_start|>{{ m.role }}\n<think>\n{{ m.reasoning_content }}"
            "\n</think>\n\n{{ m.content }}<|im_end|>\n{%- endfor %}{%- if add_generation_prompt "
            "%}<|im_start|>assistant\n<think></think>{%- endif %}")
                .format() == ninfer::models::qwen3_5::ChatFormat::Qwen3_5,
        "a template compact at one probe only was recognized as Qwen4");

    const FrontendResources owned = resources(qwen4_template_source());
    const Frontend frontend       = make_frontend(owned, false);
    failures += check(frontend.chat_format() == ninfer::models::qwen3_5::ChatFormat::Qwen4,
                      "the frontend did not take the template's chat format");
    const auto user = [](std::string text) {
        ninfer::ChatMessage message;
        message.role = ninfer::ChatRole::User;
        message.parts.push_back(ninfer::MessagePart{
            .kind = ninfer::MessagePartKind::Text, .text = std::move(text), .media = {}});
        return message;
    };
    const auto prepare = [&](ninfer::PromptOptions options,
                             std::vector<ninfer::ChatMessage> messages = {}) {
        ninfer::PromptInput input;
        input.messages =
            messages.empty() ? std::vector<ninfer::ChatMessage>{user("x")} : std::move(messages);
        input.options = std::move(options);
        return frontend.prepare(std::move(input));
    };
    const auto text = [&](const ninfer::models::qwen3_5::PreparedPrompt& prompt) {
        return frontend.detokenize_text(prompt.token_ids());
    };
    const std::string head = "<|im_start|>system\nReasoning effort is set to ";
    const std::string tail = ".<|im_end|>\n<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n";

    const auto thinking = prepare({});
    failures +=
        check(text(thinking) == head + "high" + tail + "<think>" &&
                  thinking.summary().starts_in_reasoning,
              "the Qwen4 prompt does not end in the compact thinking opener at effort high");
    const std::string off = head + "off" + tail + "<think></think>";
    const auto disabled   = prepare({.enable_thinking = false});
    failures += check(text(disabled) == off && !disabled.summary().starts_in_reasoning,
                      "Qwen4 thinking off did not render effort off and an empty think block");
    failures += check(
        text(prepare({.reasoning_effort = ninfer::ReasoningEffort::None})) == off &&
            text(prepare({.chat_template_kwargs_json = R"({"reasoning_effort":"off"})"})) == off,
        "effort none or off did not render as the Qwen4 template's off");
    for (const auto [effort, name] : {std::pair{ninfer::ReasoningEffort::Low, "low"},
                                      std::pair{ninfer::ReasoningEffort::High, "high"},
                                      std::pair{ninfer::ReasoningEffort::XHigh, "xhigh"}}) {
        failures +=
            check(text(prepare({.reasoning_effort = effort})) == head + name + tail + "<think>",
                  "a Qwen4 effort did not reach the template");
    }
    failures += check(throws_invalid_argument([&] {
                          (void)prepare({.reasoning_effort = ninfer::ReasoningEffort::Medium});
                      }),
                      "the Qwen4 template accepted an effort it does not know");
    // off is none in the Qwen3.5 format too.
    const Frontend qwen35  = make_frontend(resources(), false);
    const auto qwen35_text = [&](ninfer::PromptOptions options) {
        return qwen35.detokenize_text(
            qwen35
                .prepare(
                    ninfer::PromptInput{.messages = {user("x")}, .options = std::move(options)})
                .token_ids());
    };
    failures += check(qwen35_text({.chat_template_kwargs_json = R"({"reasoning_effort":"off"})"}) ==
                          qwen35_text({.enable_thinking = false}),
                      "the Qwen3.5 chat format did not take the effort off as none");

    // History: compact reasoning, the tool call attached to the content, the tool turn.
    ninfer::ChatMessage assistant;
    assistant.role              = ninfer::ChatRole::Assistant;
    assistant.reasoning_content = "r";
    assistant.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "y", .media = {}});
    assistant.tool_calls.push_back(ninfer::ToolCall{
        .id = "c1", .name = "get_weather", .arguments_json = R"({"city":"Roma"})"});
    ninfer::ChatMessage result;
    result.role         = ninfer::ChatRole::Tool;
    result.tool_call_id = "c1";
    result.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "18C", .media = {}});
    const auto history = prepare({}, {user("x"), assistant, result});
    const std::string turn =
        "<|im_start|>assistant\n<think>r</think>y<tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nRoma\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
        "<|im_start|>tool\n18C\n<|im_end|>\n<|im_start|>assistant\n<think>";
    failures += check(text(history).ends_with(turn),
                      "the Qwen4 history lost compact reasoning, the tool call or the tool turn");
    // The execution frontiers follow the compact layout: after the assistant header, after
    // "<think>" and after "</think>", in the closed turn and at the generation prompt.
    const auto& frontiers = FrontendFactory::inspect(history).identity.rewrite_execution_frontiers;
    const auto ids        = history.token_ids();
    std::vector<std::uint32_t> expected;
    for (std::size_t index = 0; index < ids.size(); ++index) {
        if (ids[index] == 248068 || ids[index] == 248069) {
            if (ids[index] == 248068) { expected.push_back(static_cast<std::uint32_t>(index)); }
            expected.push_back(static_cast<std::uint32_t>(index + 1));
        }
    }
    failures += check(frontiers == expected && expected.size() == 5,
                      "the Qwen4 prompt did not split execution after <think> and </think>");

    // Output: reasoning split without separators, at the bare close.
    const auto feed = [&](const ninfer::models::qwen3_5::PreparedPrompt& prompt,
                          std::string_view generated, bool stop,
                          ninfer::ThinkingControlOptions control = {}) {
        auto session = frontend.make_output_session(
            prompt, {}, ninfer::OutputOptions{.tool_name_max_length = 64}, control);
        std::vector<ninfer::TokenId> tokens = fixture_tokenizer().encode(generated);
        if (stop) { tokens.push_back(6); }
        const auto decision = session.preview_model(
            tokens, static_cast<std::uint32_t>(tokens.size() + (stop ? 1 : 0)),
            ninfer::FinishReason::OutputLimit);
        const auto output = session.commit_preview();
        return std::tuple{std::move(session), decision,
                          channel_text(output, ninfer::OutputChannel::Reasoning),
                          channel_text(output, ninfer::OutputChannel::Content)};
    };
    {
        auto [session, decision, reasoning, content] =
            feed(thinking, "I'm\nthinking</think>Hello, world!\nWhat's up?", false);
        failures += check(reasoning == "I'm\nthinking" && content == "Hello, world!\nWhat's up?" &&
                              decision.prefix_execution_split_after ==
                                  fixture_tokenizer().encode("I'm\nthinking</think>").size(),
                          "compact reasoning was not split at the bare </think>");
    }
    {
        auto [session, decision, reasoning, content] =
            feed(disabled, "Hello, world!\nWhat's up?", false);
        failures += check(reasoning.empty() && content == "Hello, world!\nWhat's up?",
                          "Qwen4 output with thinking off did not stay content");
    }
    const std::string special_function =
        R"({"type":"function","function":{"name":"special_function","parameters":{"type":"object","properties":{"arg1":{"type":"integer"}},"required":["arg1"]}}})";
    const std::string special_function_with_opt =
        R"({"type":"function","function":{"name":"special_function_with_opt","parameters":{"type":"object","properties":{"arg1":{"type":"integer"},"arg2":{"type":"integer"}},"required":["arg1"]}}})";
    {
        const auto tools = prepare({.tool_jsons = {special_function}});
        auto [session, decision, reasoning, content] =
            feed(tools,
                 "I'm\nthinking</think>Let me check.<tool_call>\n<function=special_function>\n"
                 "<parameter=arg1>\n1\n</parameter>\n</function>\n</tool_call>",
                 true);
        const auto calls = session.take_tool_calls();
        failures +=
            check(reasoning == "I'm\nthinking" && content == "Let me check." && calls.size() == 1 &&
                      calls[0].name == "special_function" &&
                      nlohmann::json::parse(calls[0].arguments_json) == nlohmann::json{{"arg1", 1}},
                  "a Qwen4 tool call attached to the content was not parsed");
    }
    {
        const auto tools = prepare({.enable_thinking = false,
                                    .tool_jsons = {special_function, special_function_with_opt}});
        auto [session, decision, reasoning, content] =
            feed(tools,
                 "<tool_call>\n<function=special_function>\n<parameter=arg1>\n1\n</parameter>\n"
                 "</function>\n</tool_call><tool_call>\n<function=special_function_with_opt>\n"
                 "<parameter=arg1>\n1\n</parameter>\n<parameter=arg2>\n2\n</parameter>\n"
                 "</function>\n</tool_call>",
                 true);
        const auto calls = session.take_tool_calls();
        failures += check(reasoning.empty() && content.empty() && calls.size() == 2 &&
                              calls[0].name == "special_function" &&
                              calls[1].name == "special_function_with_opt" &&
                              nlohmann::json::parse(calls[1].arguments_json) ==
                                  nlohmann::json{{"arg1", 1}, {"arg2", 2}},
                          "adjacent Qwen4 tool calls were not parsed");
    }
    {
        // As in llama.cpp, a tool call that opens inside the Qwen4 reasoning ends it: the call is
        // parsed and the thinking count stops at its opening tag. Qwen3.5 keeps it as reasoning.
        const std::string generated =
            "I'm\nthinking<tool_call>\n<function=special_function>\n<parameter=arg1>\n1\n"
            "</parameter>\n</function>\n</tool_call>";
        const auto tools = prepare({.tool_jsons = {special_function}});
        auto [session, decision, reasoning, content] =
            feed(tools, generated, true, ninfer::ThinkingControlOptions{.budget = 1000});
        const auto calls = session.take_tool_calls();
        failures += check(reasoning == "I'm\nthinking" && content.empty() && calls.size() == 1 &&
                              calls[0].name == "special_function" &&
                              session.thinking_stats().model_thinking_tokens ==
                                  fixture_tokenizer().encode("I'm\nthinking<tool_call>").size(),
                          "a tool call opened inside the Qwen4 reasoning did not end it");
        auto split       = frontend.make_output_session(tools, {}, {});
        const auto bytes = fixture_tokenizer().encode("plan <tool_c");
        (void)split.preview_model(bytes, 100, ninfer::FinishReason::OutputLimit);
        failures +=
            check(channel_text(split.commit_preview(), ninfer::OutputChannel::Reasoning) == "plan ",
                  "a partial tool-call tag was published as Qwen4 reasoning");

        const auto qwen35_prompt            = qwen35.prepare(ninfer::PromptInput{
                       .messages = {user("x")},
                       .options  = {.enable_thinking = true, .tool_jsons = {special_function}}});
        auto qwen35_session                 = qwen35.make_output_session(qwen35_prompt, {});
        std::vector<ninfer::TokenId> tokens = fixture_tokenizer().encode(generated);
        tokens.push_back(6);
        (void)qwen35_session.preview_model(tokens, static_cast<std::uint32_t>(tokens.size() + 1),
                                           ninfer::FinishReason::OutputLimit);
        const auto output = qwen35_session.commit_preview();
        failures += check(channel_text(output, ninfer::OutputChannel::Reasoning) == generated &&
                              qwen35_session.take_tool_calls().empty(),
                          "a tool-call tag ended the Qwen3.5 reasoning");
    }
    {
        // The thinking budget closes with the guidance and the bare close.
        auto session = frontend.make_output_session(thinking, {}, {},
                                                    ninfer::ThinkingControlOptions{.budget = 2});
        (void)session.preview_model(std::array<ninfer::TokenId, 2>{0, 0}, 20,
                                    ninfer::FinishReason::OutputLimit);
        (void)session.commit_preview();
        const auto pending = session.pending_control_tokens();
        const std::vector<ninfer::TokenId> control(pending.begin(), pending.end());
        failures += check(fixture_tokenizer().decode(control) ==
                              std::string(kThinkingControlGuidance.substr(
                                  0, kThinkingControlGuidance.size() - 1)) +
                                  "</think>",
                          "the Qwen4 thinking control does not end with the bare close");
        const auto decision =
            session.preview_control(control, static_cast<std::uint32_t>(control.size() + 1));
        const auto output = session.commit_preview();
        failures += check(decision.prefix_execution_split_after == control.size() &&
                              channel_text(output, ninfer::OutputChannel::Content).empty(),
                          "the Qwen4 thinking control did not close at its last token");
    }
    const ninfer::ReasoningGuardTokens guard = frontend.reasoning_guard_tokens();
    failures += check(guard.close_suffix == std::vector<ninfer::TokenId>{248069} &&
                          guard.think_close == std::vector<ninfer::TokenId>{248069} &&
                          guard.think_open == std::vector<ninfer::TokenId>{248068},
                      "the Qwen4 retry and EOS guard tokens are not the compact tags");
    const ninfer::ReasoningGuardTokens qwen35_guard = qwen35.reasoning_guard_tokens();
    failures += check(qwen35_guard.close_suffix == fixture_tokenizer().encode("\n</think>\n\n") &&
                          qwen35_guard.think_open == fixture_tokenizer().encode("<think>\n"),
                      "the Qwen3.5 retry and EOS guard tokens changed");
    return failures;
}

// Qwen4's tokenizer marks <think>, </think>, <tool_call> and </tool_call> special. Message text
// still never becomes those tokens, the template's tags do, and the output reading, the thinking
// control, the retry and the EOS guard still see them.
FrontendResources qwen4_special_resources() {
    FrontendResources source = resources(qwen4_template_source());
    auto tokenizer           = nlohmann::json::parse(source.tokenizer_json);
    auto config              = nlohmann::json::parse(source.tokenizer_config_json);
    tokenizer["normalizer"]  = nullptr;
    for (auto& token : tokenizer["added_tokens"]) {
        if (token["id"] == 248068 || token["id"] == 248069) token["special"] = true;
    }
    for (const auto& [id, content] :
         {std::pair{248058, "<tool_call>"}, std::pair{248059, "</tool_call>"}}) {
        tokenizer["added_tokens"].push_back(added(id, content, true));
    }
    for (auto& [key, token] : config["added_tokens_decoder"].items()) {
        if (key == "248068" || key == "248069") token["special"] = true;
    }
    config["added_tokens_decoder"]["248058"] = decoder_added("<tool_call>", true);
    config["added_tokens_decoder"]["248059"] = decoder_added("</tool_call>", true);
    source.tokenizer_json                    = tokenizer.dump();
    source.tokenizer_config_json             = config.dump();
    return source;
}

int test_qwen4_special_tags() {
    int failures = 0;
    try {
        const FrontendResources owned = qwen4_special_resources();
        const Frontend frontend       = make_frontend(owned, false);
        const fi::Tokenizer tokenizer(
            {owned.tokenizer_json, owned.tokenizer_config_json, owned.generation_config_json});
        const std::string special_function =
            R"({"type":"function","function":{"name":"special_function","parameters":{"type":"object","properties":{"arg1":{"type":"integer"}},"required":["arg1"]}}})";
        ninfer::ChatMessage message;
        message.role = ninfer::ChatRole::User;
        message.parts.push_back(ninfer::MessagePart{
            .kind = ninfer::MessagePartKind::Text, .text = "x <think></tool_call>", .media = {}});
        ninfer::PromptInput input;
        input.messages.push_back(std::move(message));
        input.options.tool_jsons = {special_function};
        const auto prompt        = frontend.prepare(std::move(input));
        const auto ids           = prompt.token_ids();
        const auto count         = [&](ninfer::TokenId id) {
            return std::count(ids.begin(), ids.end(), id);
        };
        // The template's <tool_call>/</tool_call> in the tool instructions and the final <think>.
        failures += check(count(248068) == 1 && ids.back() == 248068 && count(248058) == 1 &&
                              count(248059) == 1 && prompt.summary().starts_in_reasoning,
                          "Qwen4 special tags were read in message text or lost in the template");

        const auto feed = [&](std::string_view generated, ninfer::ThinkingControlOptions control) {
            auto session = frontend.make_output_session(
                prompt, {}, ninfer::OutputOptions{.tool_name_max_length = 64}, control);
            std::vector<ninfer::TokenId> tokens = tokenizer.encode(generated);
            tokens.push_back(6);
            (void)session.preview_model(tokens, static_cast<std::uint32_t>(tokens.size() + 1),
                                        ninfer::FinishReason::OutputLimit);
            const auto output = session.commit_preview();
            return std::tuple{session.take_tool_calls(),
                              channel_text(output, ninfer::OutputChannel::Reasoning),
                              channel_text(output, ninfer::OutputChannel::Content)};
        };
        const std::string call = "<tool_call>\n<function=special_function>\n<parameter=arg1>\n1\n"
                                 "</parameter>\n</function>\n</tool_call>";
        {
            const auto [calls, reasoning, content] =
                feed("I'm\nthinking</think>Let me check." + call, {});
            failures += check(reasoning == "I'm\nthinking" && content == "Let me check." &&
                                  calls.size() == 1 && calls[0].name == "special_function",
                              "special </think> and <tool_call> did not split the Qwen4 output");
        }
        {
            const auto [calls, reasoning, content] = feed("plan" + call, {.budget = 1000});
            failures += check(reasoning == "plan" && content.empty() && calls.size() == 1,
                              "a special <tool_call> did not end the Qwen4 reasoning");
        }
        {
            auto session = frontend.make_output_session(
                prompt, {}, {}, ninfer::ThinkingControlOptions{.budget = 2});
            (void)session.preview_model(std::array<ninfer::TokenId, 2>{0, 0}, 1000,
                                        ninfer::FinishReason::OutputLimit);
            (void)session.commit_preview();
            const auto pending = session.pending_control_tokens();
            const std::vector<ninfer::TokenId> control(pending.begin(), pending.end());
            (void)session.preview_control(control, static_cast<std::uint32_t>(control.size() + 1));
            const auto output = session.commit_preview();
            failures += check(control.back() == 248069 &&
                                  channel_text(output, ninfer::OutputChannel::Content).empty() &&
                                  !channel_text(output, ninfer::OutputChannel::Reasoning).empty(),
                              "the Qwen4 thinking control did not close on the special </think>");
        }
        const auto guard = frontend.reasoning_guard_tokens();
        failures += check(guard.close_suffix == std::vector<ninfer::TokenId>{248069} &&
                              guard.think_open == std::vector<ninfer::TokenId>{248068},
                          "the Qwen4 retry and EOS guard tokens are not the special tags");
    } catch (const std::exception& error) {
        std::cerr << "Qwen4 special tags: " << error.what() << '\n';
        ++failures;
    }
    return failures;
}

int test_reasoning_split(const Frontend& frontend) {
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.continuation    = ninfer::PromptContinuationMode::NewAssistantTurn;
    input.options.enable_thinking = true;
    auto prompt                   = frontend.prepare(std::move(input));

    auto canonical_session = frontend.make_output_session(prompt, {});
    const std::vector<ninfer::TokenId> canonical_tokens =
        fixture_tokenizer().encode("thought\n</think>\n\n");
    const auto canonical = canonical_session.preview_model(
        canonical_tokens, static_cast<std::uint32_t>(canonical_tokens.size() + 1U),
        ninfer::FinishReason::OutputLimit);
    int failures =
        check(canonical.accepted_tokens == canonical_tokens.size() && !canonical.finished() &&
                  canonical.prefix_execution_split_after == canonical_tokens.size(),
              "canonical reasoning close did not publish its exact token execution frontier");
    (void)canonical_session.commit_preview();

    auto session = frontend.make_output_session(prompt, {});
    const std::array<ninfer::TokenId, 2> tokens{3, 4};
    const auto decision = session.preview_model(tokens, 2, ninfer::FinishReason::OutputLimit);
    failures += check(decision.accepted_tokens == 2 &&
                          decision.finish_reason == ninfer::FinishReason::OutputLimit &&
                          !decision.prefix_execution_split_after,
                      "reasoning close inside a mixed token produced an execution frontier");
    const auto output = session.commit_preview();
    failures += check(channel_text(output, ninfer::OutputChannel::Reasoning) == "thought",
                      "reasoning channel did not remove the close marker");
    failures += check(channel_text(output, ninfer::OutputChannel::Content) == "answer",
                      "content channel did not strip the post-thinking separator");
    failures += check(session.reasoning_tokens() == 2,
                      "reasoning token usage did not count accepted reasoning tokens exactly");
    const ninfer::ThinkingBudgetStats unlimited = session.thinking_stats();
    failures += check(!unlimited.configured_budget && unlimited.model_thinking_tokens == 2 &&
                          unlimited.injected_tokens == 0 && !unlimited.applied,
                      "uncapped thinking did not count its model-origin thinking tokens");
    const std::uint32_t canonical_thinking =
        canonical_session.thinking_stats().model_thinking_tokens;
    failures +=
        check(canonical_thinking == canonical_session.reasoning_tokens() &&
                  canonical_thinking > 0 && canonical_thinking < canonical_tokens.size(),
              "uncapped thinking count disagrees with reasoning usage at a canonical close");

    auto raw_session = frontend.make_output_session(prompt, {}, ninfer::OutputOptions{.raw = true});
    (void)raw_session.preview_model(tokens, 2, ninfer::FinishReason::OutputLimit);
    (void)raw_session.commit_preview();
    failures += check(raw_session.reasoning_tokens() == 0 &&
                          raw_session.thinking_stats().model_thinking_tokens == 2,
                      "raw presentation hid the model-origin thinking count");

    ninfer::ChatMessage direct_message;
    direct_message.role = ninfer::ChatRole::User;
    direct_message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput direct_input;
    direct_input.messages.push_back(std::move(direct_message));
    direct_input.options.continuation    = ninfer::PromptContinuationMode::NewAssistantTurn;
    direct_input.options.enable_thinking = false;
    auto direct_prompt                   = frontend.prepare(std::move(direct_input));
    auto direct_session                  = frontend.make_output_session(direct_prompt, {});
    (void)direct_session.preview_model(tokens, 2, ninfer::FinishReason::OutputLimit);
    (void)direct_session.commit_preview();
    failures += check(direct_session.thinking_stats().model_thinking_tokens == 0,
                      "a response without thinking counted thinking tokens");
    return failures;
}

ninfer::models::qwen3_5::PreparedPrompt thinking_prompt(const Frontend& frontend) {
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.continuation    = ninfer::PromptContinuationMode::NewAssistantTurn;
    input.options.enable_thinking = true;
    return frontend.prepare(std::move(input));
}

int test_thinking_budget_control(const Frontend& frontend) {
    auto prompt = thinking_prompt(frontend);
    ninfer::StopPolicy stop;
    stop.strings.push_back(
        ninfer::StopString{.text = "limited", .channel = ninfer::OutputChannel::Reasoning});
    auto session =
        frontend.make_output_session(prompt, stop, {}, ninfer::ThinkingControlOptions{.budget = 2});
    int failures = check(session.model_token_budget_remaining(20) == 2,
                         "thinking budget did not clamp the model round license");

    const std::array<ninfer::TokenId, 2> model_tokens{0, 0};
    const auto boundary =
        session.preview_model(model_tokens, 20, ninfer::FinishReason::OutputLimit);
    failures +=
        check(boundary.accepted_tokens == model_tokens.size() && !boundary.finished() &&
                  boundary.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl,
              "thinking boundary did not request target control");
    const auto model_output = session.commit_preview();
    failures += check(channel_text(model_output, ninfer::OutputChannel::Reasoning) == "xx",
                      "model-origin thinking output was not published before control");

    const std::span<const ninfer::TokenId> pending = session.pending_control_tokens();
    failures += check(pending.size() > 1,
                      "thinking boundary did not expose a multi-token canonical control span");
    const std::vector<ninfer::TokenId> control(pending.begin(), pending.end());
    failures += check(
        throws_invalid_argument([&] {
            session.validate_generation_capacity(static_cast<std::uint32_t>(2 + control.size()));
        }),
        "planning accepted a capacity that cannot fit control plus a post-close model token");
    session.validate_generation_capacity(static_cast<std::uint32_t>(3 + control.size()));

    const auto control_decision = session.preview_control(control, 18);
    failures +=
        check(control_decision.accepted_tokens == control.size() && !control_decision.finished() &&
                  control_decision.prefix_execution_split_after == control.size(),
              "canonical thinking control was not accepted atomically");
    const auto control_output = session.commit_preview();
    failures += check(channel_text(control_output, ninfer::OutputChannel::Reasoning) ==
                              kThinkingControlGuidance &&
                          channel_text(control_output, ninfer::OutputChannel::Content).empty(),
                      "thinking control was truncated by caller stops or published to content");
    const ninfer::ThinkingBudgetStats stats = session.thinking_stats();
    failures += check(stats.configured_budget == 2 && stats.model_thinking_tokens == 2 &&
                          stats.injected_tokens == control.size() && stats.applied &&
                          session.pending_control_tokens().empty() &&
                          session.model_token_budget_remaining(17) == 17,
                      "thinking control accounting or post-close license is incorrect");

    const auto content_decision = session.preview_model(std::array<ninfer::TokenId, 1>{0}, 17,
                                                        ninfer::FinishReason::OutputLimit);
    failures +=
        check(!content_decision.finished(), "post-control model token unexpectedly terminated");
    const auto content_output = session.commit_preview();
    failures += check(channel_text(content_output, ninfer::OutputChannel::Content) == "x",
                      "post-control model output did not enter the content channel");

    auto natural_prompt  = thinking_prompt(frontend);
    auto natural_session = frontend.make_output_session(
        natural_prompt, {}, {}, ninfer::ThinkingControlOptions{.budget = 2});
    const auto natural = natural_session.preview_model(std::array<ninfer::TokenId, 2>{3, 4}, 20,
                                                       ninfer::FinishReason::OutputLimit);
    failures += check(!natural.finished() &&
                          natural.continuation == ninfer::runtime::ContinuationAction::Decode,
                      "natural thinking close at the budget boundary requested control");
    (void)natural_session.commit_preview();
    failures += check(natural_session.pending_control_tokens().empty() &&
                          !natural_session.thinking_stats().applied,
                      "natural thinking close left control armed");

    auto terminal_prompt  = thinking_prompt(frontend);
    auto terminal_session = frontend.make_output_session(
        terminal_prompt, {}, {}, ninfer::ThinkingControlOptions{.budget = 1});
    const auto terminal = terminal_session.preview_model(std::array<ninfer::TokenId, 1>{6}, 10,
                                                         ninfer::FinishReason::OutputLimit);
    failures += check(terminal.finish_reason == ninfer::FinishReason::StopToken &&
                          terminal.continuation == ninfer::runtime::ContinuationAction::Decode,
                      "terminal token at the thinking boundary did not take priority");
    (void)terminal_session.commit_preview();
    failures += check(terminal_session.pending_control_tokens().empty(),
                      "terminal thinking boundary left control pending");

    auto limit_prompt  = thinking_prompt(frontend);
    auto limit_session = frontend.make_output_session(limit_prompt, {}, {},
                                                      ninfer::ThinkingControlOptions{.budget = 1});
    const auto limited = limit_session.preview_model(std::array<ninfer::TokenId, 1>{0}, 1,
                                                     ninfer::FinishReason::ContextCapacity);
    failures += check(limited.finish_reason == ninfer::FinishReason::ContextCapacity &&
                          limited.continuation == ninfer::runtime::ContinuationAction::Decode,
                      "total capacity did not take priority at the thinking boundary");
    (void)limit_session.commit_preview();

    auto raw_prompt = thinking_prompt(frontend);
    auto raw_session =
        frontend.make_output_session(raw_prompt, {}, ninfer::OutputOptions{.raw = true},
                                     ninfer::ThinkingControlOptions{.budget = 1});
    const auto raw_boundary = raw_session.preview_model(std::array<ninfer::TokenId, 1>{0}, 10,
                                                        ninfer::FinishReason::OutputLimit);
    failures +=
        check(raw_boundary.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl,
              "raw presentation disabled semantic thinking control");
    (void)raw_session.commit_preview();
    const std::vector<ninfer::TokenId> raw_tokens(raw_session.pending_control_tokens().begin(),
                                                  raw_session.pending_control_tokens().end());
    (void)raw_session.preview_control(raw_tokens, 9);
    const auto raw_output = raw_session.commit_preview();
    failures += check(channel_text(raw_output, ninfer::OutputChannel::Content) == kThinkingControl,
                      "raw output did not preserve the inserted control representation");
    return failures;
}

int test_utf8_and_hidden_eos(const Frontend& frontend) {
    auto prompt             = frontend.prepare_tokens({0});
    auto session            = frontend.make_output_session(prompt, {});
    int failures            = 0;
    std::uint32_t remaining = 4;
    for (const ninfer::TokenId token : {10, 11}) {
        const auto decision = session.preview_model(std::array<ninfer::TokenId, 1>{token},
                                                    remaining, ninfer::FinishReason::OutputLimit);
        failures += check(decision.accepted_tokens == 1 && !decision.finished(),
                          "partial UTF-8 token unexpectedly ended generation");
        const auto output = session.commit_preview();
        remaining -= decision.accepted_tokens;
        failures += check(output.empty(), "partial UTF-8 codepoint was published");
    }
    const auto complete_decision = session.preview_model(
        std::array<ninfer::TokenId, 1>{12}, remaining, ninfer::FinishReason::OutputLimit);
    failures += check(complete_decision.accepted_tokens == 1 && !complete_decision.finished(),
                      "complete UTF-8 token unexpectedly ended generation");
    const auto complete = session.commit_preview();
    failures += check(channel_text(complete, ninfer::OutputChannel::Content) == "中",
                      "UTF-8 codepoint was not published when complete");

    const auto decode_generated = [&](const std::vector<ninfer::TokenId>& tokens,
                                      bool one_token_per_round) {
        auto generated_prompt  = frontend.prepare_tokens({0});
        auto generated_session = frontend.make_output_session(generated_prompt, {});
        std::string text;
        std::uint32_t budget = static_cast<std::uint32_t>(tokens.size());
        if (one_token_per_round) {
            for (const ninfer::TokenId token : tokens) {
                const auto decision =
                    generated_session.preview_model(std::array<ninfer::TokenId, 1>{token}, budget,
                                                    ninfer::FinishReason::OutputLimit);
                budget -= decision.accepted_tokens;
                text += channel_text(generated_session.commit_preview(),
                                     ninfer::OutputChannel::Content);
            }
        } else {
            (void)generated_session.preview_model(tokens, budget,
                                                  ninfer::FinishReason::OutputLimit);
            text = channel_text(generated_session.commit_preview(), ninfer::OutputChannel::Content);
        }
        return text;
    };

    struct Utf8Case {
        std::vector<ninfer::TokenId> tokens;
        std::string expected;
        const char* label;
    };

    const std::string replacement(kUtf8Replacement);
    const std::vector<Utf8Case> utf8_cases = {
        {{10, 1}, replacement + "helloST", "invalid continuation after leading byte"},
        {{10, 11, 1}, replacement + "helloST", "maximal incomplete subpart"},
        {{11, 1}, replacement + "helloST", "isolated continuation byte"},
        {{10, 11}, replacement, "terminal incomplete suffix"},
        {{kByteE0Token, kByte80Token, kByte80Token},
         replacement + replacement + replacement,
         "overlong codepoint"},
        {{kByteEDToken, kByteA0Token, kByte80Token},
         replacement + replacement + replacement,
         "surrogate codepoint"},
        {{kByteF4Token, kByte90Token, kByte80Token, kByte80Token},
         replacement + replacement + replacement + replacement,
         "out-of-range codepoint"},
        {{kByteF5Token, 1}, replacement + "helloST", "invalid leading byte"},
        {{kByteC2Token, kByteA2Token}, "¢", "valid two-byte codepoint"},
        {{kByteF0Token, kByte9FToken, kByte98Token, kByte80Token},
         "😀",
         "valid four-byte codepoint"},
    };
    for (const Utf8Case& test : utf8_cases) {
        const std::string batched = decode_generated(test.tokens, false);
        const std::string split   = decode_generated(test.tokens, true);
        failures += check(batched == test.expected, test.label);
        failures += check(split == test.expected, test.label);
        failures += check(split == batched,
                          "generated UTF-8 recovery changed across decode-round boundaries");
    }

    auto repaired_stop_prompt = frontend.prepare_tokens({0});
    ninfer::StopPolicy repaired_stop;
    repaired_stop.strings.push_back(ninfer::StopString{.text = "STOP"});
    auto repaired_stop_session = frontend.make_output_session(repaired_stop_prompt, repaired_stop);
    const auto repaired_stop_decision = repaired_stop_session.preview_model(
        std::array<ninfer::TokenId, 3>{10, 1, 2}, 3, ninfer::FinishReason::OutputLimit);
    failures += check(repaired_stop_decision.finish_reason == ninfer::FinishReason::StopString,
                      "UTF-8 recovery hid a following stop string");
    const auto repaired_stop_output = repaired_stop_session.commit_preview();
    failures += check(channel_text(repaired_stop_output, ninfer::OutputChannel::Content) ==
                          replacement + "hello",
                      "UTF-8 recovery changed stop-string publication");

    auto repaired_reasoning_prompt  = thinking_prompt(frontend);
    auto repaired_reasoning_session = frontend.make_output_session(repaired_reasoning_prompt, {});
    const auto repaired_reasoning_decision = repaired_reasoning_session.preview_model(
        std::array<ninfer::TokenId, 3>{10, 3, 4}, 3, ninfer::FinishReason::OutputLimit);
    failures +=
        check(repaired_reasoning_decision.finish_reason == ninfer::FinishReason::OutputLimit,
              "UTF-8 recovery changed reasoning termination");
    const auto repaired_reasoning_output = repaired_reasoning_session.commit_preview();
    failures += check(channel_text(repaired_reasoning_output, ninfer::OutputChannel::Reasoning) ==
                              replacement + "thought" &&
                          channel_text(repaired_reasoning_output, ninfer::OutputChannel::Content) ==
                              "answer",
                      "UTF-8 recovery changed reasoning/content channel routing");

    auto eos_prompt         = frontend.prepare_tokens({0});
    auto eos_session        = frontend.make_output_session(eos_prompt, {});
    const auto eos_decision = eos_session.preview_model(std::array<ninfer::TokenId, 1>{6}, 2,
                                                        ninfer::FinishReason::OutputLimit);
    failures += check(eos_decision.accepted_tokens == 1 &&
                          eos_decision.finish_reason == ninfer::FinishReason::StopToken,
                      "default EOS token did not end generation");
    const auto eos = eos_session.commit_preview();
    failures += check(eos.empty(), "default EOS token was published");

    auto raw_prompt  = frontend.prepare_tokens({0});
    auto raw_session = frontend.make_output_session(
        raw_prompt, {}, ninfer::OutputOptions{.raw = true, .preserve_special_tokens = false});
    const auto raw_eos_decision = raw_session.preview_model(std::array<ninfer::TokenId, 1>{6}, 2,
                                                            ninfer::FinishReason::OutputLimit);
    failures += check(raw_eos_decision.accepted_tokens == 1 &&
                          raw_eos_decision.finish_reason == ninfer::FinishReason::StopToken,
                      "raw EOS token did not end generation");
    const auto raw_eos = raw_session.commit_preview();
    failures += check(channel_text(raw_eos, ninfer::OutputChannel::Content) == "<eos>",
                      "raw output did not preserve the terminal special token");
    return failures;
}

int test_disabled_vision() {
    auto source = resources();
    source.preprocessor_config_json.clear();
    source.video_preprocessor_config_json.clear();
    const Frontend frontend = make_frontend(source, false);
    int failures = check(throws_invalid_argument([&] { (void)frontend.prepare(image_input()); }),
                         "Vision-disabled frontend accepted media during prepare");
    failures += check(throws_invalid_argument([&] { (void)frontend.count_tokens(image_input()); }),
                      "Vision-disabled frontend accepted media during token counting");

    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    failures += check(frontend.prepare(std::move(input)).summary().prompt_tokens != 0,
                      "Vision-disabled frontend rejected a text prompt");
    return failures;
}

int test_invalid_media_classification() {
    const Frontend frontend = make_frontend(resources());
    auto invalid_image      = [] {
        ninfer::PromptInput input                    = image_input();
        input.messages[0].parts[0].media.bytes       = {0x00, 0x01, 0x02};
        input.messages[0].parts[0].media.source_name = "invalid-image.bin";
        return input;
    };
    auto is_invalid_media = [](const auto& operation) {
        try {
            operation();
        } catch (const ninfer::RequestError& error) {
            return error.kind() == ninfer::RequestErrorKind::InvalidMedia;
        }
        return false;
    };
    int failures = check(is_invalid_media([&] { (void)frontend.prepare(invalid_image()); }),
                         "invalid image preparation lost its typed request error");
    failures += check(is_invalid_media([&] { (void)frontend.count_tokens(invalid_image()); }),
                      "invalid image token counting lost its typed request error");
    return failures;
}

int test_media_cache_reuses_immutable_payload() {
    const Frontend frontend = make_frontend(resources());
    auto first              = frontend.prepare(image_input());
    auto second             = frontend.prepare(image_input());
    const auto& first_data  = FrontendFactory::inspect(first);
    const auto& second_data = FrontendFactory::inspect(second);
    int failures            = check(
        first_data.prepare.media_cache_misses == 1 && first_data.prepare.media_cache_hits == 0 &&
            first_data.prepare.built_patch_bytes == 16 * 1536 * sizeof(std::uint16_t),
        "first media preparation did not publish one cache miss");
    failures += check(
        second_data.prepare.media_cache_hits == 1 && second_data.prepare.media_cache_misses == 0 &&
            second_data.prepare.built_patch_bytes == 0 &&
            second_data.prepare.reused_patch_bytes == 16 * 1536 * sizeof(std::uint16_t),
        "second media preparation did not use the prepared-media cache");
    failures +=
        check(first_data.media_payloads.size() == 1 && second_data.media_payloads.size() == 1 &&
                  first_data.media_payloads.front() == second_data.media_payloads.front(),
              "cache hit did not share the immutable per-item patch payload");
    const ninfer::MediaCacheSummary cache = frontend.media_cache_summary();
    failures += check(cache.entries == 1 && cache.misses == 1 && cache.hits == 1 &&
                          cache.retained_bytes == 16 * 1536 * sizeof(std::uint16_t) &&
                          cache.live_bytes == cache.retained_bytes &&
                          cache.preprocess_threads >= 1 && cache.preprocess_threads <= 16,
                      "Frontend media-cache accounting does not describe the retained payload");
    return failures;
}

int test_media_payload_outlives_frontend_cache() {
    ninfer::models::qwen3_5::PreparedPrompt survivor;
    {
        const Frontend frontend = make_frontend(resources());
        survivor                = frontend.prepare(image_input());
    }
    const auto& data = FrontendFactory::inspect(survivor);
    return check(data.media_payloads.size() == 1 && data.media_payloads.front() &&
                     data.media_payloads.front()->patch_elements == 16 * 1536 &&
                     near(bf16_value(data.media_payloads.front()->span().front()), -1.0F),
                 "request-pinned media payload did not survive its Frontend cache owner");
}

int test_media_live_bytes_follow_last_payload_reference() {
    vision::MediaPreprocessCache cache(0, 1ULL << 20, 1);
    auto payload = cache.allocate_payload(1536, {});
    int failures = check(cache.stats().live_bytes == 1536 * sizeof(std::uint16_t),
                         "media live-byte account did not charge the allocated payload");
    payload.reset();
    failures += check(cache.stats().live_bytes == 0,
                      "media live-byte account did not release the final payload reference");
    return failures;
}

int test_media_cache_singleflight() {
    auto cache = std::make_shared<vision::MediaPreprocessCache>(1ULL << 20, 2ULL << 20);
    vision::MediaCacheKey key;
    key.digest.front() = 0x5a;

    std::promise<void> producer_started;
    std::future<void> producer_started_future = producer_started.get_future();
    std::promise<void> release_producer;
    std::shared_future<void> release_future = release_producer.get_future().share();
    std::atomic<int> builders{0};
    std::array<vision::PreparedMedia, 2> results;
    std::array<std::exception_ptr, 2> errors;
    std::array<vision::MediaCacheRequestStats, 2> request_stats;

    const auto builder = [&]() {
        const int count = ++builders;
        if (count == 1) { producer_started.set_value(); }
        release_future.wait();
        auto payload                    = cache->allocate_payload(1536, {});
        payload->mutable_span().front() = 42;
        vision::Item item;
        item.grid = {1, 1, 1};
        return vision::PreparedMedia{std::move(item), std::move(payload)};
    };
    const auto run = [&](std::size_t index) {
        try {
            results[index] = cache->get_or_prepare(key, {}, builder, request_stats[index]);
        } catch (...) { errors[index] = std::current_exception(); }
    };

    std::thread first(run, 0);
    producer_started_future.wait();
    std::thread second(run, 1);
    const auto wait_limit = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (cache->stats().singleflight_waits == 0 &&
           std::chrono::steady_clock::now() < wait_limit) {
        std::this_thread::yield();
    }
    release_producer.set_value();
    first.join();
    second.join();

    return check(!errors[0] && !errors[1] && builders == 1 && results[0].payload &&
                     results[0].payload == results[1].payload &&
                     cache->stats().singleflight_waits == 1,
                 "concurrent identical media did not collapse into one preprocessing flight");
}

int test_media_cache_runs_independent_misses_in_parallel() {
    auto cache = std::make_shared<vision::MediaPreprocessCache>(1ULL << 20, 2ULL << 20, 4);
    std::array<vision::PendingMedia, 4> pending;
    std::atomic<int> started{0};
    std::atomic<int> active{0};
    std::atomic<int> maximum_active{0};

    for (std::size_t index = 0; index < pending.size(); ++index) {
        vision::MediaCacheKey key;
        key.digest.front() = static_cast<std::uint8_t>(index + 1);
        pending[index]     = cache->begin_prepare(key, {}, [&, index] {
            ++started;
            const int now = ++active;
            int maximum   = maximum_active.load();
            while (now > maximum && !maximum_active.compare_exchange_weak(maximum, now)) {}
            const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(1);
            while (started.load() != static_cast<int>(pending.size()) &&
                   std::chrono::steady_clock::now() < limit) {
                std::this_thread::yield();
            }
            auto payload                    = cache->allocate_payload(1536, {});
            payload->mutable_span().front() = static_cast<std::uint16_t>(index);
            --active;
            vision::Item item;
            item.grid = {1, 1, 1};
            return vision::PreparedMedia{std::move(item), std::move(payload)};
        });
    }

    vision::MediaCacheRequestStats request_stats;
    std::array<vision::PreparedMedia, 4> results;
    for (std::size_t index = 0; index < pending.size(); ++index) {
        results[index] = cache->await(pending[index], {}, request_stats);
    }
    return check(started == 4 && maximum_active == 4 && request_stats.misses == 4 &&
                     cache->stats().preprocess_threads == 4 && results.back().payload &&
                     results.back().payload->span().front() == 3,
                 "independent media misses did not use the bounded preprocessing pool");
}

int test_many_images_prepare_in_one_parallel_batch() {
    const Frontend frontend = make_frontend(resources());
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    for (int index = 0; index < 19; ++index) {
        ninfer::MessagePart image;
        image.kind               = ninfer::MessagePartKind::Media;
        image.media.kind         = ninfer::MediaKind::Image;
        image.media.bytes        = gradient_ppm();
        image.media.bytes.back() = static_cast<std::uint8_t>(index);
        image.media.media_type   = "image/x-portable-pixmap";
        image.media.source_name  = "parallel-" + std::to_string(index) + ".ppm";
        message.parts.push_back(std::move(image));
    }
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    const auto prepared = frontend.prepare(std::move(input));
    const auto& data    = FrontendFactory::inspect(prepared);
    return check(data.vision_items.size() == 19 && data.media_payloads.size() == 19 &&
                     data.prepare.media_cache_misses == 19 && data.prepare.raw_patches == 19 * 16 &&
                     frontend.media_cache_summary().preprocess_threads > 1,
                 "one request with 19 distinct images did not complete as a parallel media batch");
}

int test_media_preparation_cancellation() {
    const Frontend frontend = make_frontend(resources());
    ninfer::PreparationControl control{
        .deadline     = {},
        .cancellation = ninfer::CancellationView([] { return true; }),
    };
    try {
        (void)frontend.prepare(image_input(), control);
    } catch (const ninfer::RequestError& error) {
        return check(error.kind() == ninfer::RequestErrorKind::Cancelled &&
                         frontend.media_cache_summary().entries == 0,
                     "cancelled media preparation published a cache entry");
    }
    return check(false, "cancelled media preparation completed successfully");
}

// Oracle mode (tools/ref_q4/frontend_oracle.py): the frontend on the tokenizer and template files
// given as arguments, driven by JSON lines on stdin, one JSON line out per input line.
//   {"text": s, "special": b}   -> {"ids": [...]}  (special=false: no added token is recognized)
//   {"messages": [...], "tools": [...], "kwargs": {...}, "add_generation_prompt": b,
//    "continue_final_message": b}  -> {"format", "text", "ids" (text-only), "starts_in_reasoning"}
// Messages, tools and kwargs are those of Hugging Face apply_chat_template; a reasoning_effort that
// is not an effort name of the API ("off") reaches the template through chat_template_kwargs.
int run_oracle(const char* tokenizer_json, const char* tokenizer_config_json,
               const char* generation_config_json, const char* chat_template) {
    using Json        = nlohmann::ordered_json;
    const auto config = read_file(tokenizer_config_json);
    const auto tokens = std::make_shared<const fi::Tokenizer>(fi::TokenizerResources{
        read_file(tokenizer_json), config, read_file(generation_config_json)});
    Json special      = Json::object();
    const Json parsed = Json::parse(config);
    for (const char* key : {"bos_token", "eos_token", "pad_token", "unk_token", "sep_token",
                            "cls_token", "mask_token"}) {
        if (!parsed.contains(key) || parsed[key].is_null()) continue;
        if (parsed[key].is_string())
            special[key] = parsed[key];
        else if (parsed[key].is_object() && parsed[key].contains("content"))
            special[key] = parsed[key]["content"];
    }
    if (parsed.contains("additional_special_tokens"))
        special["additional_special_tokens"] = parsed["additional_special_tokens"];
    const auto compiled =
        fi::CompiledChatTemplate::resolve(read_file(chat_template), chat_template, special);
    FrontendResources owned;
    owned.tokenizer_json         = read_file(tokenizer_json);
    owned.tokenizer_config_json  = config;
    owned.chat_template_jinja    = read_file(chat_template);
    owned.generation_config_json = read_file(generation_config_json);
    const Frontend frontend      = make_frontend(owned, false);
    const auto role              = [](const std::string& name) {
        if (name == "system") return ninfer::ChatRole::System;
        if (name == "developer") return ninfer::ChatRole::Developer;
        if (name == "user") return ninfer::ChatRole::User;
        if (name == "assistant") return ninfer::ChatRole::Assistant;
        if (name == "tool") return ninfer::ChatRole::Tool;
        throw std::invalid_argument("oracle: unknown role " + name);
    };
    for (std::string line; std::getline(std::cin, line);) {
        Json result;
        try {
            const Json input = Json::parse(line);
            if (input.contains("text")) {
                const auto ids =
                    tokens->encode(input.at("text").get<std::string>(),
                                   {.parse_added_tokens = input.value("special", true)});
                result["ids"] = ids;
            } else if (input.contains("response_ids")) {
                // The reading of a reply: the ids the model generates after the prompt of a
                // one-user-turn chat with these tools and options.
                ninfer::ChatMessage user;
                user.role = ninfer::ChatRole::User;
                user.parts.push_back(ninfer::MessagePart{
                    .kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
                ninfer::PromptInput prompt_input;
                prompt_input.messages.push_back(std::move(user));
                const Json kwargs = input.value("kwargs", Json::object());
                if (kwargs.contains("enable_thinking"))
                    prompt_input.options.enable_thinking = kwargs["enable_thinking"].get<bool>();
                for (const Json& tool : input.value("tools", Json::array()))
                    prompt_input.options.tool_jsons.push_back(tool.dump());
                const auto prompt = frontend.prepare(std::move(prompt_input));
                auto session      = frontend.make_output_session(
                    prompt, {}, ninfer::OutputOptions{.tool_name_max_length = 64});
                const auto ids = input.at("response_ids").get<std::vector<ninfer::TokenId>>();
                const auto decided =
                    session.preview_model(ids, static_cast<std::uint32_t>(ids.size() + 1),
                                          ninfer::FinishReason::OutputLimit);
                std::string reasoning, content;
                for (const auto& delta : session.commit_preview()) {
                    (delta.channel == ninfer::OutputChannel::Reasoning ? reasoning : content) +=
                        delta.text;
                }
                if (!decided.finished()) {
                    (void)session.preview_terminal(ninfer::FinishReason::OutputLimit);
                    for (const auto& delta : session.commit_preview()) {
                        (delta.channel == ninfer::OutputChannel::Reasoning ? reasoning : content) +=
                            delta.text;
                    }
                }
                result["starts_in_reasoning"] = prompt.summary().starts_in_reasoning;
                result["reasoning_content"]   = reasoning;
                result["content"]             = content;
                result["tool_calls"]          = Json::array();
                for (const auto& call : session.take_tool_calls()) {
                    result["tool_calls"].push_back(
                        {{"name", call.name}, {"arguments", Json::parse(call.arguments_json)}});
                }
            } else {
                std::vector<fi::ChatMessage> messages;
                bool media = false;
                for (const Json& item : input.at("messages")) {
                    fi::ChatMessage message;
                    message.role       = role(item.at("role").get<std::string>());
                    const Json content = item.value("content", Json(nullptr));
                    if (content.is_string()) {
                        message.parts.push_back(
                            fi::ChatPart::text_part(content.get<std::string>()));
                    } else if (content.is_array()) {
                        for (const Json& part : content) {
                            const auto type = part.at("type").get<std::string>();
                            if (type == "text") {
                                message.parts.push_back(
                                    fi::ChatPart::text_part(part.at("text").get<std::string>()));
                            } else if (type == "image" || type == "video") {
                                media = true;
                                message.parts.push_back(type == "image" ? fi::ChatPart::image({})
                                                                        : fi::ChatPart::video({}));
                            } else {
                                throw std::invalid_argument("oracle: unknown part " + type);
                            }
                        }
                    }
                    message.reasoning_content = item.value("reasoning_content", std::string());
                    message.tool_call_id      = item.value("tool_call_id", std::string());
                    for (const Json& call : item.value("tool_calls", Json::array())) {
                        message.tool_calls.push_back(fi::ToolCall{
                            .id             = call.value("id", std::string()),
                            .name           = call.at("function").at("name").get<std::string>(),
                            .arguments_json = call.at("function").at("arguments").dump()});
                    }
                    messages.push_back(std::move(message));
                }
                fi::ChatRenderOptions options;
                options.add_generation_prompt = input.value("add_generation_prompt", true);
                if (input.value("continue_final_message", false))
                    options.continuation = ninfer::PromptContinuationMode::ContinueFinalAssistant;
                const Json kwargs = input.value("kwargs", Json::object());
                if (kwargs.contains("enable_thinking"))
                    options.enable_thinking = kwargs["enable_thinking"].get<bool>();
                if (kwargs.contains("preserve_thinking"))
                    options.preserve_thinking = kwargs["preserve_thinking"].get<bool>();
                if (kwargs.contains("reasoning_effort")) {
                    const auto name = kwargs["reasoning_effort"].get<std::string>();
                    for (const auto value :
                         {ninfer::ReasoningEffort::None, ninfer::ReasoningEffort::Minimal,
                          ninfer::ReasoningEffort::Low, ninfer::ReasoningEffort::Medium,
                          ninfer::ReasoningEffort::High, ninfer::ReasoningEffort::XHigh,
                          ninfer::ReasoningEffort::Max}) {
                        if (ninfer::reasoning_effort_name(value) == name)
                            options.reasoning_effort = value;
                    }
                    if (!options.reasoning_effort)
                        options.chat_template_kwargs_json = Json{{"reasoning_effort", name}}.dump();
                }
                for (const Json& tool : input.value("tools", Json::array()))
                    options.tool_jsons.push_back(tool.dump());
                const fi::RenderedChat rendered = compiled.render(messages, options);
                result["format"] =
                    std::string(ninfer::models::qwen3_5::chat_format_name(compiled.format()));
                result["text"]                = rendered.text;
                result["starts_in_reasoning"] = rendered.starts_in_reasoning;
                if (!media) result["ids"] = fi::encode_rendered_chat(*tokens, rendered).input_ids;
            }
        } catch (const std::exception& error) { result["error"] = error.what(); }
        std::cout << result.dump() << '\n';
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 6 && std::string_view(argv[1]) == "--oracle") {
        return run_oracle(argv[2], argv[3], argv[4], argv[5]);
    }
    const FrontendResources owned = resources();
    const Frontend frontend       = make_frontend(owned);
    int failures                  = 0;
    failures += test_declared_frontend_semantics();
    failures += test_tokenizer_config_merge();
    failures += test_bpe_merge_order();
    failures += test_null_normalizer();
    failures += test_ignore_merges();
    failures += test_qwen4_chat_format();
    failures += test_qwen4_special_tags();
    failures += test_boundary_aware_tokenization();
    failures += test_rendered_special_tokens();
    failures += test_repeated_special_tokens_scan_linearly();
    failures += test_bounded_tokenizer_prefix();
    failures += test_context_capacity_guard();
    failures += test_selected_template_instruction_prefix();
    failures += test_assistant_continuation();
    failures += test_rewrite_checkpoint_trace();
    failures += test_adjacent_tool_message_boundary();
    failures += test_literal_cache_boundary();
    failures += test_selected_template_recovery_boundary();
    failures += test_official_resource_guards();
    failures += test_template_file_execution();
    failures += test_invalid_public_part_enums(frontend);
    failures += test_text_and_image_prepare(frontend);
    failures += test_reasoning_continuation(frontend);
    failures += test_media_token_ids_come_from_tokenizer();
    failures += test_template_media_contract();
    failures += test_image_resize_rejection_policy();
    failures += test_explicit_leading_instruction_cache_boundary();
    failures += test_engine_candidates_beside_protocol_automatic();
    failures += test_engine_candidate_after_each_leading_message();
    failures += test_declared_message_end_has_no_engine_candidate();
    failures += test_declared_single_system_keeps_its_engine_candidate();
    failures += test_breakpoint_inside_a_message_stays_there();
    failures += test_anthropic_breakpoint_inside_a_message_stays_there();
    failures += test_turn_anchor_stays_before_the_branch();
    failures += test_turn_anchor_keeps_its_boundary_where_frontiers_do_not_split();
    failures += test_turn_anchor_without_a_reply_is_dropped();
    failures += test_leading_message_candidates_stay_within_the_bound();
    failures += test_media_admission_uses_aggregate_resources(frontend);
    failures += test_multimodal_prompt_over_removed_32k_cap(frontend);
    failures += test_prompt_vision_ceiling_is_configurable(owned);
    failures += test_attention_pairs_are_diagnostic(frontend);
    failures += test_video_prepare(frontend);
    failures += test_cross_round_stop(frontend);
    failures += test_same_token_stop_priority(frontend);
    failures += test_terminal_flush(frontend);
    failures += test_structured_tool_output();
    failures += test_tool_output_end();
    failures += test_streamed_trailing_prose();
    failures += test_reasoning_split(frontend);
    failures += test_thinking_budget_control(frontend);
    failures += test_utf8_and_hidden_eos(frontend);
    failures += test_media_cache_reuses_immutable_payload();
    failures += test_media_payload_outlives_frontend_cache();
    failures += test_media_live_bytes_follow_last_payload_reference();
    failures += test_media_cache_singleflight();
    failures += test_media_cache_runs_independent_misses_in_parallel();
    failures += test_many_images_prepare_in_one_parallel_batch();
    failures += test_media_preparation_cancellation();
    failures += test_invalid_media_classification();
    failures += test_disabled_vision();
    return failures == 0 ? 0 : 1;
}
