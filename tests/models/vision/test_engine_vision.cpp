// Images through the public Engine on an artifact of Inkling 2 or Muse Glimmer 1.5 with the
// vision component (their synthetic ones, or the released models with their towers), at --tp 1 or 2
// with the tower on --vision-device. The images are noise PPMs built here; every Engine prefills
// in chunks of 16 tokens, so the larger images are cut by chunks.
//
// Parts (--part; by default all but kept and greedy; each builds its own Engine):
//   options      the prompt ceiling is checked against the model's item ceiling (4096 without
//                max_vision_tokens): max_prompt_vision_tokens 4095 is refused, 8192 accepted.
//                Every other part runs with 8192 too.
//   determinism  an image prompt generates the same ids twice and runs the tower; another image
//                of the same grid (the same prompt tokens) generates other ids, so the image
//                reaches the output; a prompt with two images is deterministic as well.
//   chunks       a chunk that reads an image's rows ends where the next image's rows begin, so two
//                images can cut a prompt into more chunks than its length needs: the same two
//                images before texts of 16 consecutive lengths (every residue modulo the chunk)
//                each generate every requested token.
//   lanes        --max-concurrency 4 without the context cache: four prompts with images
//                submitted together generate the ids each generates alone. The Engine prefills
//                one prompt at a time and the Program encodes the items of one prompt at a time:
//                a second prompt's images never start while the first's are being spliced.
//   reuse        prefix reuse in chunks of one token (resumed and cold runs then split the prompt
//                alike and must agree bit for bit): the same turn again starts at its end and
//                encodes nothing; a second turn over the same image resumes at the first turn's
//                prompt anchor and encodes the new image; the same turn over
//                another image of the same grid (the same tokens) starts from the root; a resident
//                sequence whose prompt ends inside an image's tokens is not resumed by the prompt
//                with that image, nor is the one of a request cancelled there; a prompt of raw
//                tokens with the image placeholders and no image does not resume a sequence with
//                images. Every one generates the ids of the same prompt from the root
//                (allow_prefix_reuse = false).
//   kept         (models that keep several conversations and shared leading blocks) with a system
//                message long enough to share, the same question about two images of one grid (the
//                same tokens): the first conversation reads the block, the second starts from its
//                end and encodes its own image; the next turn of each, the other's in between,
//                resumes at its own prompt anchor and encodes nothing. Every one generates the ids
//                of the same prompt from the root.
//   greedy       (--cases FIXTURE selects it; on the released model with its tower) the greedy
//                cases of the fixture (tools/ref_ink/engine_greedy_fixture.py from
//                tools/ref_ink/greedy.py): the prompt ids are the reference's, and the generated
//                ids are the reference's to the end or to a first divergence where the reference's
//                top-1/top-2 margin is at most the fixture's margin_limit (rule (c) of
//                docs/maintainer/inkling2-model.md, Verification), and the generated text holds
//                the words of the case's "expect" (what the image shows: a divergence at a near-tie
//                passes the rule even when the image is lost). Prints the generated ids, every
//                first divergence and how many cases agree over their first 32 tokens. Prefill
//                chunks of --prefill-chunk tokens (the Engine's default without it).
//
// Usage: ninfer_engine_vision_test --artifact X.ninfer [--tp 1|2] [--vision-device N]
//        [--draft-tokens K] (K > 0: with the artifact's DFlash2 drafter)
//        [--part options|determinism|chunks|lanes|reuse|kept] [--cases FIXTURE
//        [--prefill-chunk N]]. Without --artifact it skips (77).

#include "ninfer/engine.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;

constexpr std::uint32_t kMaxContext            = 2048;
constexpr std::uint32_t kPromptVisionTokens    = 8192;
constexpr std::uint32_t kItemTokens            = 4096;
constexpr std::uint32_t kPrefillChunk          = 16;
constexpr std::uint32_t kOutputTokens          = 24;
constexpr std::uint32_t kLanes                 = 4;
constexpr std::string_view kDescribe           = "Describe this image.";
constexpr std::string_view kCount              = "How many shapes are in this image?";
constexpr std::string_view kSecondTurnQuestion = "Compare it with this one.";
constexpr std::uint32_t kGreedyContext         = 8192;
constexpr std::uint32_t kKeptContext           = 8192;
constexpr std::uint32_t kSharedTokens          = 1024; // the shortest leading block shared
constexpr std::size_t kAgreementTokens         = 32;

int failures = 0;

void check(bool condition, const std::string& what) {
    std::printf("%s %s\n", condition ? "ok  " : "FAIL", what.c_str());
    if (!condition) { ++failures; }
}

struct Setup {
    std::string artifact;
    int tp = 1;
    std::optional<int> vision_device;
    std::uint32_t draft_tokens = 0;
    std::filesystem::path cases;
    std::uint32_t greedy_chunk = EngineOptions{}.prefill_chunk;
};

EngineOptions engine_options(const Setup& setup) {
    EngineOptions options;
    options.artifact_path            = setup.artifact;
    options.tp                       = setup.tp;
    options.devices                  = setup.tp == 2 ? std::vector<int>{0, 1} : std::vector<int>{0};
    options.max_context              = kMaxContext;
    options.kv_capacity              = KvCapacityPolicy::explicit_capacity(kMaxContext);
    options.max_concurrency          = 1;
    options.prefill_chunk            = kPrefillChunk;
    options.enable_vision            = true;
    options.vision_device            = setup.vision_device;
    options.max_prompt_vision_tokens = kPromptVisionTokens;
    if (setup.draft_tokens > 0) {
        options.speculative.backend      = SpeculativeBackend::DFlash2;
        options.speculative.draft_tokens = setup.draft_tokens;
    }
    return options;
}

// A PPM of noise: every channel of every pixel from a hash of its place and the seed.
struct Image {
    int width          = 0;
    int height         = 0;
    std::uint32_t seed = 0;

    [[nodiscard]] std::vector<std::uint8_t> ppm() const {
        const std::string header =
            "P6\n" + std::to_string(width) + ' ' + std::to_string(height) + "\n255\n";
        std::vector<std::uint8_t> out(header.begin(), header.end());
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                for (std::uint32_t c = 0; c < 3; ++c) {
                    std::uint32_t h =
                        ((static_cast<std::uint32_t>(y * width + x) * 3U + c) * 0x9E3779B1U) ^
                        (seed * 0x85EBCA77U);
                    h ^= h >> 15;
                    h *= 0x2C1B3C6DU;
                    h ^= h >> 12;
                    out.push_back(static_cast<std::uint8_t>(h >> 24));
                }
            }
        }
        return out;
    }
};

// Same grid, other pixels: 6 tokens on Inkling 2, 15 on Glimmer.
const Image kImageA{.width = 120, .height = 80, .seed = 1};
const Image kImageB{.width = 120, .height = 80, .seed = 2};
// More than 16 tokens (20 and 48), cut by the chunks.
const Image kImageC{.width = 200, .height = 160, .seed = 3};
// Sides that are no multiple of a token's: 4 and 6 tokens.
const Image kImageD{.width = 61, .height = 79, .seed = 4};

MessagePart image_part(const Image& image) {
    MessagePart part;
    part.kind              = MessagePartKind::Media;
    part.media.kind        = MediaKind::Image;
    part.media.bytes       = image.ppm();
    part.media.media_type  = "image/x-portable-pixmap";
    part.media.source_name = "noise.ppm";
    return part;
}

MessagePart text_part(std::string_view text) {
    return MessagePart{.kind = MessagePartKind::Text, .text = std::string(text), .media = {}};
}

ChatMessage user(std::vector<const Image*> images, std::string_view text) {
    ChatMessage message;
    message.role = ChatRole::User;
    for (const Image* image : images) { message.parts.push_back(image_part(*image)); }
    message.parts.push_back(text_part(text));
    return message;
}

PromptInput chat(std::vector<ChatMessage> messages) {
    PromptInput input;
    input.messages = std::move(messages);
    return input;
}

// The first turn about `first`, then a second turn that shows `second`.
PromptInput second_turn(const Image& first, const Image& second) {
    ChatMessage answer;
    answer.role = ChatRole::Assistant;
    answer.parts.push_back(text_part("It is a field of colored noise."));
    std::vector<ChatMessage> messages;
    messages.push_back(user({&first}, kDescribe));
    messages.push_back(std::move(answer));
    messages.push_back(user({&second}, kSecondTurnQuestion));
    return chat(std::move(messages));
}

std::vector<TokenId> ids_of(const PreparedPrompt& prompt) {
    const auto ids = prompt.token_ids();
    return {ids.begin(), ids.end()};
}

RequestOptions greedy(bool allow_reuse) {
    RequestOptions options;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.requested_output_tokens = kOutputTokens;
    options.execution.allow_prefix_reuse      = allow_reuse;
    return options;
}

struct Run {
    std::vector<TokenId> generated;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t reused        = 0;
    PrefixReusePath path        = PrefixReusePath::Root;
    double vision_seconds       = 0.0;
};

Run report(GenerationResult result, const char* label) {
    Run out{.generated      = std::move(result.generated_token_ids),
            .prompt_tokens  = result.prompt.prompt_tokens,
            .reused         = result.reused_prompt_tokens,
            .path           = result.prefix_reuse_path,
            .vision_seconds = result.timings.vision_seconds};
    std::printf("%-22s prompt %4u | reused %4u | path %d | generated %zu | vision %.4f s\n", label,
                out.prompt_tokens, out.reused, static_cast<int>(out.path), out.generated.size(),
                out.vision_seconds);
    return out;
}

Run run(Engine& engine, PreparedPrompt prompt, bool allow_reuse, const char* label) {
    return report(engine.generate(std::move(prompt), greedy(allow_reuse)), label);
}

// Tokens [begin, end) of the prompt's largest image: the longest run of equal tokens.
struct ImageRows {
    std::size_t begin = 0;
    std::size_t end   = 0;
};

ImageRows largest_image(const std::vector<TokenId>& tokens) {
    ImageRows out;
    for (std::size_t i = 0, n = 0; i < tokens.size(); i += n) {
        for (n = 1; i + n < tokens.size() && tokens[i + n] == tokens[i];) { ++n; }
        if (n > out.end - out.begin) { out = {.begin = i, .end = i + n}; }
    }
    if (out.end - out.begin < 2) { throw std::runtime_error("the prompt has no image"); }
    return out;
}

// Asks for the request's cancellation once `after` tokens of its prompt are read.
class CancelAfter final : public OutputSink {
public:
    explicit CancelAfter(std::size_t after) : after_(after) {}

    void start(GenerationStart) override {}

    void progress(PromptProgress progress) override { read_ = progress.processed_prompt_tokens; }

    void timing(GenerationTimingObservation) override {}

    void publish(OutputDelta) override {}

    [[nodiscard]] CancellationView view() {
        return CancellationView([this] { return read_ >= after_; });
    }

    [[nodiscard]] std::size_t read() const { return read_; }

private:
    std::size_t after_;
    std::atomic<std::size_t> read_ = 0;
};

void part_options(const Setup& setup) {
    EngineOptions below            = engine_options(setup);
    below.max_prompt_vision_tokens = kItemTokens - 1;
    std::string message;
    try {
        Engine engine(below);
    } catch (const std::invalid_argument& error) { message = error.what(); }
    check(message.find(std::to_string(kItemTokens)) != std::string::npos,
          "max_prompt_vision_tokens below the model's item ceiling is refused naming it (\"" +
              message + "\")");
    std::string accepted = "accepted";
    try {
        Engine engine(engine_options(setup));
    } catch (const std::invalid_argument& error) { accepted = error.what(); }
    check(accepted == "accepted", "max_prompt_vision_tokens " +
                                      std::to_string(kPromptVisionTokens) +
                                      " without max_vision_tokens: " + accepted);
}

void part_determinism(const Setup& setup) {
    Engine engine(engine_options(setup));
    check(engine.count_tokens(chat({user({&kImageA}, kDescribe)})) ==
              engine.prepare(chat({user({&kImageA}, kDescribe)})).token_ids().size(),
          "count_tokens equals the prepared prompt's length");
    const Run a1 = run(engine, engine.prepare(chat({user({&kImageA}, kDescribe)})), false, "A");
    const Run a2 =
        run(engine, engine.prepare(chat({user({&kImageA}, kDescribe)})), false, "A again");
    const Run b =
        run(engine, engine.prepare(chat({user({&kImageB}, kDescribe)})), false, "B (A's grid)");
    check(a1.vision_seconds > 0.0 && b.vision_seconds > 0.0, "the tower encodes the images");
    check(a1.generated == a2.generated, "the same image prompt generates the same ids");
    check(a1.prompt_tokens == b.prompt_tokens, "A and B have the same prompt length");
    check(a1.generated != b.generated, "another image of the same grid generates other ids");
    const Run two1 =
        run(engine, engine.prepare(chat({user({&kImageC, &kImageD}, kDescribe)})), false, "C + D");
    const Run two2 = run(engine, engine.prepare(chat({user({&kImageC, &kImageD}, kDescribe)})),
                         false, "C + D again");
    check(two1.generated == two2.generated, "a prompt with two images generates the same ids");
}

void part_chunks(const Setup& setup) {
    Engine engine(engine_options(setup));
    std::vector<bool> seen(kPrefillChunk, false);
    std::uint32_t residues = 0;
    std::string text(kDescribe);
    for (std::uint32_t words = 0; words < 4 * kPrefillChunk && residues < kPrefillChunk;
         ++words, text += " a") {
        PreparedPrompt prompt    = engine.prepare(chat({user({&kImageD, &kImageC}, text)}));
        const std::size_t length = prompt.token_ids().size();
        if (seen[length % kPrefillChunk]) { continue; }
        seen[length % kPrefillChunk] = true;
        ++residues;
        const std::string label = "D + C, " + std::to_string(length) + " tokens";
        try {
            const Run result = run(engine, std::move(prompt), false, label.c_str());
            check(result.generated.size() == kOutputTokens,
                  label + ": every requested token is generated");
        } catch (const std::exception& failure) {
            check(false, label + " failed: " + failure.what());
            return;
        }
    }
    check(residues == kPrefillChunk, "the prompts cover every length modulo the chunk");
}

void part_lanes(const Setup& setup) {
    EngineOptions options   = engine_options(setup);
    options.max_concurrency = kLanes;
    options.kv_capacity     = KvCapacityPolicy::explicit_capacity(kLanes * kMaxContext);
    options.context_cache   = ContextCacheOptions{.enabled = false};
    Engine engine(options);
    const std::vector<std::vector<const Image*>> images = {
        {&kImageC}, {&kImageA, &kImageC}, {&kImageD}, {&kImageB, &kImageD}};
    std::vector<Run> alone;
    for (std::size_t i = 0; i < images.size(); ++i) {
        alone.push_back(run(engine, engine.prepare(chat({user(images[i], kDescribe)})), false,
                            ("alone " + std::to_string(i)).c_str()));
    }
    std::vector<GenerationHandle> handles;
    for (const auto& prompt_images : images) {
        handles.push_back(
            engine.submit(engine.prepare(chat({user(prompt_images, kDescribe)})), greedy(false)));
    }
    for (std::size_t i = 0; i < handles.size(); ++i) {
        const std::string label = "together " + std::to_string(i);
        try {
            const Run together = report(handles[i].wait(), label.c_str());
            check(together.generated == alone[i].generated,
                  label + " generates the ids it generates alone");
        } catch (const std::exception& failure) {
            check(false, label + " failed: " + failure.what());
        }
    }
}

void part_reuse(const Setup& setup) {
    EngineOptions options = engine_options(setup);
    options.prefill_chunk = 1;
    Engine engine(options);
    const std::vector<TokenId> p1     = ids_of(engine.prepare(chat({user({&kImageA}, kDescribe)})));
    const std::vector<TokenId> turn_a = ids_of(engine.prepare(second_turn(kImageA, kImageD)));
    check(turn_a.size() > p1.size() && std::equal(p1.begin(), p1.end(), turn_a.begin()),
          "the second turn's tokens start with the first turn's prompt");

    // The same image: the anchor; the new image in the suffix is encoded.
    const Run r1 = run(engine, engine.prepare(chat({user({&kImageA}, kDescribe)})), true, "A");
    check(r1.path == PrefixReusePath::Root, "the first turn starts from the root");
    const Run again = run(engine, engine.prepare(chat({user({&kImageA}, kDescribe)})), true, "A");
    check(again.path == PrefixReusePath::PrivateLongAnchor && again.reused == p1.size() - 1U &&
              again.vision_seconds == 0.0 && again.generated == r1.generated,
          "the same turn again starts at its end, encodes nothing and generates the same ids");
    const Run same =
        run(engine, engine.prepare(second_turn(kImageA, kImageD)), true, "A, D resumed");
    check(same.path == PrefixReusePath::PrivateLongAnchor && same.reused == p1.size() &&
              same.vision_seconds > 0.0,
          "the second turn over the same image resumes at the prompt anchor (" +
              std::to_string(p1.size()) + " tokens) and encodes the new image");
    const Run same_cold =
        run(engine, engine.prepare(second_turn(kImageA, kImageD)), false, "A, D cold");
    check(same.generated == same_cold.generated, "the resumed turn generates the cold ids");

    // Another image of the same grid: the same tokens, another item.
    (void)run(engine, engine.prepare(chat({user({&kImageA}, kDescribe)})), true, "A");
    const Run other = run(engine, engine.prepare(second_turn(kImageB, kImageD)), true, "B, D");
    check(other.path == PrefixReusePath::Root && other.reused == 0,
          "the same turn over another image of the same grid starts from the root");
    const Run other_cold =
        run(engine, engine.prepare(second_turn(kImageB, kImageD)), false, "B, D cold");
    check(other.generated == other_cold.generated, "it generates the cold ids");
    check(other.generated != same.generated, "and not the ids of the turn over A");
    (void)run(engine, engine.prepare(chat({user({&kImageA}, kDescribe)})), true, "A");
    const Run first = run(engine, engine.prepare(chat({user({&kImageB}, kDescribe)})), true, "B");
    check(first.path == PrefixReusePath::Root && first.vision_seconds > 0.0 &&
              first.generated != r1.generated,
          "nor does the first turn over it start at the end of the one over A");

    // A resident sequence that ends inside the image's tokens.
    const std::vector<TokenId> with_c = ids_of(engine.prepare(chat({user({&kImageC}, kDescribe)})));
    const ImageRows rows              = largest_image(with_c);
    const std::size_t cut             = (rows.begin + rows.end) / 2;
    (void)run(engine,
              engine.prepare_tokens(std::vector<TokenId>(with_c.begin(), with_c.begin() + cut)),
              true, "C cut, tokens");
    const Run inside = run(engine, engine.prepare(chat({user({&kImageC}, kDescribe)})), true, "C");
    check(inside.path == PrefixReusePath::Root && inside.reused == 0,
          "a frontier inside the image is not resumed (" + std::to_string(cut) + " tokens)");
    const Run inside_cold =
        run(engine, engine.prepare(chat({user({&kImageC}, kDescribe)})), false, "C cold");
    check(inside.generated == inside_cold.generated, "it generates the cold ids");

    // A request cancelled while its prefill is inside the image: a question not asked before, or it
    // would start past the image.
    CancelAfter sink(rows.begin + 1);
    const GenerationResult cancelled =
        engine
            .submit(engine.prepare(chat({user({&kImageC}, kCount)})), greedy(true),
                    OutputConsumerMode::Streaming, {.prompt_progress = true})
            .wait(&sink, sink.view());
    check(cancelled.finish_reason == FinishReason::Cancelled && sink.read() > rows.begin &&
              sink.read() < rows.end,
          "the request is cancelled inside the image (" + std::to_string(sink.read()) +
              " tokens read, the image's are " + std::to_string(rows.begin) + " to " +
              std::to_string(rows.end) + ")");
    const Run after = run(engine, engine.prepare(chat({user({&kImageC}, kCount)})), true, "C");
    const Run after_cold =
        run(engine, engine.prepare(chat({user({&kImageC}, kCount)})), false, "C cold");
    check(after.path == PrefixReusePath::Root && after.reused == 0 &&
              after.generated == after_cold.generated,
          "what it had read is not resumed, and the same prompt generates the cold ids");

    // Raw tokens with the placeholders and no image after a sequence with the image.
    (void)run(engine, engine.prepare(chat({user({&kImageA}, kDescribe)})), true, "A");
    const Run tokens = run(engine, engine.prepare_tokens(turn_a), true, "A, D as tokens");
    check(tokens.path == PrefixReusePath::Root && tokens.reused == 0,
          "raw tokens with the placeholders do not resume a sequence with images");
    const Run tokens_cold =
        run(engine, engine.prepare_tokens(turn_a), false, "A, D as tokens cold");
    check(tokens.generated == tokens_cold.generated, "they generate the cold ids");
}

void part_kept(const Setup& setup) {
    EngineOptions options                    = engine_options(setup);
    options.max_context                      = kKeptContext;
    options.kv_capacity                      = KvCapacityPolicy::explicit_capacity(kKeptContext);
    options.context_cache.device_state_slots = 8;
    Engine engine(options);
    ChatMessage rules;
    rules.role = ChatRole::System;
    std::string text;
    for (int i = 1; engine.tokenize_text(text).size() < kSharedTokens; ++i) {
        text += "Rule " + std::to_string(i) + ": item " + std::to_string(i * 37 % 97) +
                " goes to shelf " + std::to_string(i * 53 % 89) + ".\n";
    }
    rules.parts.push_back(text_part(text));
    const auto first_turn = [&](const Image& image) {
        return chat({rules, user({&image}, kDescribe)});
    };
    const auto next_turn = [&](const Image& image) {
        ChatMessage answer;
        answer.role = ChatRole::Assistant;
        answer.parts.push_back(text_part("It is a field of colored noise."));
        return chat({rules, user({&image}, kDescribe), std::move(answer),
                     user({}, "Which color is the most frequent?")});
    };
    const std::size_t prompt = engine.prepare(first_turn(kImageA)).token_ids().size();

    const Run a = run(engine, engine.prepare(first_turn(kImageA)), true, "A");
    check(a.path == PrefixReusePath::Root && engine.runtime_stats().active_captures_completed == 1,
          "the first conversation reads the shared block, which is kept");
    const Run b = run(engine, engine.prepare(first_turn(kImageB)), true, "B (A's tokens)");
    check(b.path == PrefixReusePath::SharedStablePrefix && b.reused >= kSharedTokens &&
              b.reused < prompt && b.vision_seconds > 0.0,
          "the same tokens over another image start from the block (" + std::to_string(b.reused) +
              " tokens) and encode the image");
    check(a.generated != b.generated, "the two images generate other ids");
    std::vector<Run> next;
    for (const Image* image : {&kImageA, &kImageB}) {
        next.push_back(run(engine, engine.prepare(next_turn(*image)), true, "next turn"));
        check(next.back().path == PrefixReusePath::PrivateLongAnchor &&
                  next.back().reused == prompt && next.back().vision_seconds == 0.0,
              "the next turn resumes at its own prompt anchor (" + std::to_string(prompt) +
                  " tokens) and encodes nothing");
    }
    const auto cold = [&](PromptInput input, const Run& warm, const std::string& what) {
        const Run root = run(engine, engine.prepare(std::move(input)), false, "cold");
        check(root.path == PrefixReusePath::Root && root.generated == warm.generated,
              what + " generates the cold ids");
    };
    cold(first_turn(kImageB), b, "B from the block");
    cold(next_turn(kImageA), next[0], "A's next turn");
    cold(next_turn(kImageB), next[1], "B's next turn");
}

std::vector<std::uint8_t> read_file(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error("cannot open " + path.string()); }
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

ChatRole role_named(const std::string& name) {
    if (name == "system") { return ChatRole::System; }
    if (name == "user") { return ChatRole::User; }
    if (name == "assistant") { return ChatRole::Assistant; }
    throw std::runtime_error("unknown role " + name);
}

// A fixture message: its content a string, or parts of text and images (files beside the fixture).
ChatMessage fixture_message(const nlohmann::json& message, const std::filesystem::path& directory) {
    ChatMessage out;
    out.role                      = role_named(message.at("role").get<std::string>());
    const nlohmann::json& content = message.at("content");
    if (content.is_string()) {
        out.parts.push_back(text_part(content.get<std::string>()));
        return out;
    }
    for (const nlohmann::json& part : content) {
        if (part.at("type") == "text") {
            out.parts.push_back(text_part(part.at("text").get<std::string>()));
            continue;
        }
        MessagePart media;
        media.kind              = MessagePartKind::Media;
        media.media.kind        = MediaKind::Image;
        media.media.source_name = part.at("path").get<std::string>();
        media.media.bytes       = read_file(directory / media.media.source_name);
        out.parts.push_back(std::move(media));
    }
    return out;
}

void part_greedy(const Setup& setup) {
    const std::vector<std::uint8_t> text = read_file(setup.cases);
    const nlohmann::json fixture         = nlohmann::json::parse(text.begin(), text.end());
    const double limit                   = fixture.at("margin_limit").get<double>();
    EngineOptions options                = engine_options(setup);
    options.max_context                  = kGreedyContext;
    options.kv_capacity                  = KvCapacityPolicy::explicit_capacity(kGreedyContext);
    options.prefill_chunk                = setup.greedy_chunk;
    Engine engine(options);
    std::size_t agreeing = 0;
    for (const nlohmann::json& item : fixture.at("cases")) {
        const std::string name = item.at("name").get<std::string>();
        PromptInput input;
        for (const nlohmann::json& message : item.at("messages")) {
            input.messages.push_back(fixture_message(message, setup.cases.parent_path()));
        }
        input.options.chat_template_kwargs_json =
            nlohmann::json{{"reasoning_effort", item.at("effort")}}.dump();
        PreparedPrompt prepared = engine.prepare(std::move(input));
        check(ids_of(prepared) == item.at("prompt_ids").get<std::vector<TokenId>>(),
              name + ": the prompt ids are the reference's");
        const auto reference   = item.at("generated_ids").get<std::vector<TokenId>>();
        const auto margins     = item.at("margins").get<std::vector<double>>();
        RequestOptions request = greedy(false);
        request.execution.requested_output_tokens = static_cast<std::uint32_t>(reference.size());
        const Run run = report(engine.generate(std::move(prepared), request), name.c_str());
        std::printf("  ids");
        for (const TokenId id : run.generated) { std::printf(" %d", id); }
        std::printf("\n");
        // The reference's ids end with the end-of-turn token when it stopped on it.
        const std::size_t compared =
            item.at("stopped_on_eos").get<bool>() && run.generated.size() + 1 == reference.size()
                ? run.generated.size()
                : reference.size();
        std::size_t first = 0;
        while (first < compared && first < run.generated.size() &&
               run.generated[first] == reference[first]) {
            ++first;
        }
        agreeing += first >= std::min(kAgreementTokens, compared) ? 1U : 0U;
        if (item.contains("expect")) {
            std::string answer = engine.detokenize_text(run.generated);
            std::transform(answer.begin(), answer.end(), answer.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            for (const nlohmann::json& word : item.at("expect")) {
                check(answer.find(word.get<std::string>()) != std::string::npos,
                      name + ": the answer says " + word.get<std::string>());
            }
        }
        if (first == compared) {
            check(true, name + ": the reference's " + std::to_string(compared) + " tokens");
            continue;
        }
        const std::string engine_id =
            first < run.generated.size() ? std::to_string(run.generated[first]) : "none";
        check(margins.at(first) <= limit,
              name + ": first divergence at token " + std::to_string(first) + " (engine " +
                  engine_id + ", reference " + std::to_string(reference[first]) +
                  "), reference margin " + std::to_string(margins.at(first)) +
                  " <= " + std::to_string(limit));
    }
    std::printf("cases agreeing over their first %zu tokens: %zu of %zu\n", kAgreementTokens,
                agreeing, fixture.at("cases").size());
}

} // namespace

int main(int argc, char** argv) {
    Setup setup;
    std::string part;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string_view option = argv[i];
        if (option == "--artifact") {
            setup.artifact = argv[i + 1];
        } else if (option == "--tp") {
            setup.tp = std::atoi(argv[i + 1]);
        } else if (option == "--vision-device") {
            setup.vision_device = std::atoi(argv[i + 1]);
        } else if (option == "--part") {
            part = argv[i + 1];
        } else if (option == "--draft-tokens") {
            setup.draft_tokens = static_cast<std::uint32_t>(std::atoi(argv[i + 1]));
        } else if (option == "--cases") {
            setup.cases = argv[i + 1];
        } else if (option == "--prefill-chunk") {
            setup.greedy_chunk = static_cast<std::uint32_t>(std::atoi(argv[i + 1]));
        } else {
            std::printf("FAIL: unknown option %s\n", argv[i]);
            return 2;
        }
    }
    if (setup.artifact.empty()) {
        std::printf("skip: no --artifact\n");
        return 77;
    }
    if (!setup.cases.empty()) {
        if (!part.empty() && part != "greedy") {
            std::printf("FAIL: --cases runs the greedy part only\n");
            return 2;
        }
        part = "greedy";
    } else if (part == "greedy") {
        std::printf("FAIL: the greedy part needs --cases\n");
        return 2;
    }
    const std::vector<std::pair<std::string_view, void (*)(const Setup&)>> parts = {
        {"options", part_options}, {"determinism", part_determinism},
        {"chunks", part_chunks},   {"lanes", part_lanes},
        {"reuse", part_reuse},     {"kept", part_kept},
        {"greedy", part_greedy}};
    bool ran = false;
    for (const auto& [name, body] : parts) {
        if (part.empty() ? name == "kept" || name == "greedy" : part != name) { continue; }
        std::printf("== %s\n", std::string(name).c_str());
        body(setup);
        ran = true;
    }
    if (!ran) {
        std::printf("FAIL: unknown part %s\n", part.c_str());
        return 2;
    }
    std::printf("%s: %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
