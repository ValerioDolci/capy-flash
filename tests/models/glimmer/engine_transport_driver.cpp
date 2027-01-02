// Glimmer transport exactness driver through the public Engine. A fresh process runs one request
// with a fixed greedy prompt (raw token ids, or a deterministic image chat prompt with --vision),
// prefix reuse disabled, CUDA Graphs enabled, and dumps the deterministic result fields: generated
// token ids, accepted draft counts, finish reason, prompt/cached-prefix counts and the geometry of
// the vision prompt's image span inside its first prefill call. The image geometry is derived from
// the prepared token ids and the production slice rule, not inferred from the configured chunk
// size; --require-sliced-image makes missing slice-crossing geometry a failure. The direct arm runs
// the production peer-access entry point before loading the Engine and returns 77 when the pair
// cannot establish direct peer access; the --no-tp-p2p arm sets EngineOptions::allow_peer_access =
// false. Both arms assert the startup transport status names their expected selected route and
// that captured decode uses the mailbox.
//
// Usage: --artifact PATH --out FILE (--require-p2p|--no-tp-p2p) --prefill-chunk N
//        [--prompt-length N] [--generate N] [--draft-tokens K] [--vision]
//        [--require-sliced-image]
// Without --artifact, with fewer than two CUDA devices, or without the requested artifact
// component it skips (77).

#include "artifact/reader.h"
#include "core/device.h"
#include "models/glimmer/execution/forward.h"
#include "models/require_peer_access.h"
#include "ninfer/engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace gl = ninfer::models::glimmer;

struct Options {
    std::filesystem::path artifact;
    std::filesystem::path out;
    bool require_p2p            = false;
    bool no_tp_p2p              = false;
    bool vision                 = false;
    bool require_sliced_image   = false;
    std::uint32_t prefill_chunk = 0;
    std::uint32_t prompt_length = 0;
    std::uint32_t generate      = 0;
    std::uint32_t draft_tokens  = 0;
};

struct PromptGeometry {
    std::uint32_t prompt_tokens      = 0;
    std::uint32_t image_begin        = 0;
    std::uint32_t image_end          = 0;
    std::uint32_t first_call         = 0;
    std::uint32_t slices             = 0;
    std::uint8_t image_crosses_slice = 0;
};

template <class T>
void write_pod(std::ofstream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

struct Image {
    // Larger than a 16-token chunk, so the image's rows cross a chunk boundary.
    int width          = 200;
    int height         = 160;
    std::uint32_t seed = 3;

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

std::string repeated_words(std::size_t count) {
    static constexpr std::array<const char*, 16> kWords{
        "one",  "two", "three", "four", "five",  "six",   "seven", "eight",
        "nine", "ten", "red",   "blue", "green", "black", "white", "brown"};
    std::string out;
    out.reserve(count * 6U);
    for (std::size_t i = 0; i < count; ++i) {
        if (i != 0) { out.push_back(' '); }
        out += kWords[i % kWords.size()];
    }
    return out;
}

PromptInput vision_chat(const std::string& prefix, const std::string& question,
                        const std::string& suffix, const std::vector<std::uint8_t>& ppm) {
    PromptInput input;
    ChatMessage message;
    message.role = ChatRole::User;
    if (!prefix.empty()) {
        message.parts.push_back(MessagePart{.kind = MessagePartKind::Text, .text = prefix});
    }
    MessagePart visual;
    visual.kind              = MessagePartKind::Media;
    visual.media.kind        = MediaKind::Image;
    visual.media.bytes       = ppm;
    visual.media.media_type  = "image/x-portable-pixmap";
    visual.media.source_name = "noise.ppm";
    message.parts.push_back(std::move(visual));
    message.parts.push_back(MessagePart{.kind = MessagePartKind::Text,
                                        .text = question + (suffix.empty() ? "" : " " + suffix)});
    input.messages.push_back(std::move(message));
    return input;
}

struct ImageRows {
    std::size_t begin = 0;
    std::size_t end   = 0;
};

ImageRows largest_image(std::span<const TokenId> tokens) {
    ImageRows out;
    for (std::size_t i = 0, n = 0; i < tokens.size(); i += n) {
        for (n = 1; i + n < tokens.size() && tokens[i + n] == tokens[i];) { ++n; }
        if (n > out.end - out.begin) { out = {.begin = i, .end = i + n}; }
    }
    if (out.end - out.begin < 2) { throw std::runtime_error("the vision prompt has no image"); }
    return out;
}

std::optional<ImageRows> find_image_rows(std::span<const TokenId> tokens) {
    try {
        return largest_image(tokens);
    } catch (const std::runtime_error&) { return std::nullopt; }
}

PromptGeometry compute_geometry(std::span<const TokenId> tokens, std::uint32_t prefill_chunk,
                                std::size_t image_begin, std::size_t image_end) {
    PromptGeometry geometry;
    geometry.prompt_tokens                 = static_cast<std::uint32_t>(tokens.size());
    geometry.image_begin                   = static_cast<std::uint32_t>(image_begin);
    geometry.image_end                     = static_cast<std::uint32_t>(image_end);
    constexpr std::uint32_t kVisionCallCap = 2048; // program_impl.cpp kSharedPrefillTokens
    geometry.first_call = std::min({geometry.prompt_tokens, prefill_chunk, kVisionCallCap});
    const gl::execution::PrefillSlices slices =
        gl::execution::prefill_slices(static_cast<std::int32_t>(geometry.first_call));
    geometry.slices = static_cast<std::uint32_t>(slices.count);
    if (slices.count > 1) {
        std::uint32_t offset = 0;
        for (std::int32_t s = 0; s < slices.count; ++s) {
            const std::uint32_t columns = static_cast<std::uint32_t>(
                slices.columns(s, static_cast<std::int32_t>(geometry.first_call)));
            if (s + 1 < slices.count) {
                const std::uint32_t boundary = offset + columns;
                if (image_begin < boundary && boundary < image_end &&
                    image_end <= geometry.first_call) {
                    geometry.image_crosses_slice = 1;
                }
            }
            offset += columns;
        }
    }
    return geometry;
}

struct PreparedVision {
    PreparedPrompt prompt;
    PromptGeometry geometry;
};

void require_vision_prompt(const PreparedPrompt& prompt, std::span<const TokenId> tokens) {
    const PromptSummary summary        = prompt.summary();
    const PromptPreparationStats stats = prompt.preparation_stats();
    if (!summary.has_media || summary.prompt_tokens != tokens.size() || stats.media_items != 1 ||
        stats.vision_tokens == 0 || stats.patch_bytes == 0) {
        throw std::runtime_error(
            "the prepared vision prompt did not preprocess one image into vision tokens");
    }
}

void require_vision_rows(const PreparedPrompt& prompt, const ImageRows& rows) {
    if (rows.end - rows.begin != prompt.preparation_stats().vision_tokens) {
        throw std::runtime_error("the prepared vision placeholder run does not match its vision "
                                 "token count");
    }
}

PreparedVision prepare_vision(Engine& loaded, const Options& options) {
    const Image image;
    const std::vector<std::uint8_t> ppm = image.ppm();
    const std::string kQuestion         = "Describe this image.";
    if (!options.require_sliced_image) {
        PreparedPrompt prompt = loaded.prepare(vision_chat({}, kQuestion, {}, ppm));
        const auto tokens     = prompt.token_ids();
        require_vision_prompt(prompt, tokens);
        const ImageRows rows = largest_image(tokens);
        require_vision_rows(prompt, rows);
        return {std::move(prompt),
                compute_geometry(tokens, options.prefill_chunk, rows.begin, rows.end)};
    }
    std::size_t prefix_words = 1000;
    std::size_t suffix_words = 1200;
    for (int attempt = 0; attempt < 16; ++attempt) {
        PreparedPrompt prompt = loaded.prepare(vision_chat(repeated_words(prefix_words), kQuestion,
                                                           repeated_words(suffix_words), ppm));
        const auto tokens     = prompt.token_ids();
        require_vision_prompt(prompt, tokens);
        const auto rows = find_image_rows(tokens);
        if (!rows) { throw std::runtime_error("the vision prompt has no image rows"); }
        require_vision_rows(prompt, *rows);
        const PromptGeometry geometry =
            compute_geometry(tokens, options.prefill_chunk, rows->begin, rows->end);
        if (geometry.image_crosses_slice != 0) {
            return {.prompt = std::move(prompt), .geometry = geometry};
        }
        if (geometry.first_call < 768 || geometry.slices < 2) {
            suffix_words *= 2;
            if (suffix_words > 8192) { break; }
            continue;
        }
        const gl::execution::PrefillSlices slices =
            gl::execution::prefill_slices(static_cast<std::int32_t>(geometry.first_call));
        if (slices.count < 2) {
            suffix_words *= 2;
            continue;
        }
        const std::uint32_t boundary = static_cast<std::uint32_t>(slices.width);
        const long center            = static_cast<long>(rows->begin + rows->end) / 2;
        long delta                   = static_cast<long>(boundary) - center;
        if (delta == 0) { delta = rows->end <= boundary ? 1 : -1; }
        const std::size_t next = prefix_words > static_cast<std::size_t>(std::abs(delta))
                                     ? prefix_words - static_cast<std::size_t>(std::abs(delta))
                                     : 0;
        if (delta > 0) {
            prefix_words += static_cast<std::size_t>(delta);
        } else {
            prefix_words = next;
        }
    }
    throw std::runtime_error("cannot place the image rows across the sliced call boundary");
}

void write_result(const std::filesystem::path& path, const Options& options,
                  const GenerationResult& result, const PromptGeometry& geometry) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) { throw std::runtime_error("cannot write " + path.string()); }
    const std::uint32_t version = 2;
    write_pod(out, version);
    write_pod(out, static_cast<std::uint32_t>(options.vision));
    write_pod(out, geometry.prompt_tokens);
    write_pod(out, geometry.image_begin);
    write_pod(out, geometry.image_end);
    write_pod(out, geometry.first_call);
    write_pod(out, geometry.slices);
    write_pod(out, geometry.image_crosses_slice);
    write_pod(out, static_cast<std::uint8_t>(result.finish_reason));
    write_pod(out, static_cast<std::uint8_t>(result.prefix_reuse_path));
    write_pod(out, result.prompt.prompt_tokens);
    write_pod(out, result.reused_prompt_tokens);
    write_pod(out, result.disk_resumed_prompt_tokens);
    write_pod(out, static_cast<std::uint8_t>(result.prompt.starts_in_reasoning));
    write_pod(out, static_cast<std::uint8_t>(result.prompt.has_media));
    const std::uint64_t token_count = result.generated_token_ids.size();
    write_pod(out, token_count);
    for (const TokenId token : result.generated_token_ids) { write_pod(out, token); }
    const SpeculativeStats& speculative = result.speculative;
    write_pod(out, static_cast<std::uint8_t>(speculative.enabled));
    write_pod(out, static_cast<std::uint8_t>(speculative.backend));
    write_pod(out, speculative.draft_window);
    write_pod(out, speculative.rounds);
    write_pod(out, speculative.drafted_tokens);
    write_pod(out, speculative.accepted_tokens);
    write_pod(out, speculative.fallback_steps);
    const std::uint64_t positions = speculative.accepted_per_position.size();
    write_pod(out, positions);
    for (const std::uint64_t value : speculative.accepted_per_position) { write_pod(out, value); }
    if (!out) { throw std::runtime_error("cannot write " + path.string()); }
}

int run(const Options& options) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) {
        std::cout << "SKIP: needs 2 CUDA devices\n";
        return 77;
    }
    artifact::Reader reader(options.artifact);
    if (options.draft_tokens > 0 && !reader.directory().components.contains("dflash2")) {
        std::cout << "SKIP: the artifact has no dflash2 component\n";
        return 77;
    }
    if (options.vision && !reader.directory().components.contains("vision")) {
        std::cout << "SKIP: the artifact has no vision component\n";
        return 77;
    }
    if (options.require_p2p) {
        // The production peer-access entry point runs before the Engine loads the model. The
        // Engine loads its own ExecutionContext in this process; the enabled mapping is
        // context-wide and enable_peer_access reports the already-enabled pair as active.
        ExecutionContext probe(std::vector<int>{0, 1});
        const int skip = ninfer::test::require_direct_peer_access(probe);
        if (skip != 0) { return skip; }
    }

    EngineOptions engine;
    engine.artifact_path = options.artifact;
    engine.tp            = 2;
    engine.devices       = {0, 1};
    engine.max_context =
        options.vision
            ? 4096U
            : std::max<std::uint32_t>(2048U, options.prompt_length + options.generate + 64U);
    engine.kv_capacity     = KvCapacityPolicy::explicit_capacity(engine.max_context);
    engine.max_concurrency = 1;
    engine.prefill_chunk   = options.prefill_chunk;
    engine.use_cuda_graph  = true;
    engine.enable_vision   = options.vision;
    if (options.vision) { engine.vision_device = 1; }
    if (options.no_tp_p2p) { engine.allow_peer_access = false; }
    if (options.draft_tokens > 0) {
        engine.speculative.backend      = SpeculativeBackend::DFlash2;
        engine.speculative.draft_tokens = options.draft_tokens;
    }

    Engine loaded(engine);
    const LoadSummary load = loaded.load_summary();
    const std::string expected_eager =
        options.require_p2p ? "direct peer copies" : "pinned host exchange";
    const std::string expected_prefill =
        options.require_p2p ? "direct peer lanes + slices" : "pinned host lanes + slices";
    const bool peer_ok = options.require_p2p ? (load.peer_access && !load.peer_access_disabled)
                                             : (!load.peer_access && load.peer_access_disabled);
    if (!peer_ok || load.tp_eager_transport != expected_eager ||
        load.tp_prefill_overlap != expected_prefill || load.tp_transport != "mailbox" ||
        !load.tp_mailbox_fallback.empty()) {
        std::cerr << "FAIL: requested " << (options.require_p2p ? "direct" : "host")
                  << " arm, got peer_access=" << load.peer_access
                  << " peer_access_disabled=" << load.peer_access_disabled << " eager='"
                  << load.tp_eager_transport << "' prefill='" << load.tp_prefill_overlap
                  << "' transport='" << load.tp_transport << "' mailbox_fallback='"
                  << load.tp_mailbox_fallback << "'\n";
        return 1;
    }
    std::cout << "transport arm=" << (options.require_p2p ? "require-p2p" : "no-tp-p2p")
              << " peer_access=" << load.peer_access
              << " peer_access_disabled=" << load.peer_access_disabled << " eager='"
              << load.tp_eager_transport << "' prefill='" << load.tp_prefill_overlap
              << "' transport='" << load.tp_transport << "'\n";

    PromptGeometry geometry;
    PreparedPrompt prepared = [&] {
        if (options.vision) {
            PreparedVision vision = prepare_vision(loaded, options);
            geometry              = vision.geometry;
            if (options.require_sliced_image && geometry.image_crosses_slice == 0) {
                throw std::runtime_error(
                    "the prepared image prompt does not cross a slice boundary");
            }
            std::cout << "vision geometry prompt " << geometry.prompt_tokens << " image ["
                      << geometry.image_begin << ',' << geometry.image_end << ") call "
                      << geometry.first_call << " slices " << geometry.slices << " crossing "
                      << int(geometry.image_crosses_slice) << '\n';
            return std::move(vision.prompt);
        }
        std::vector<TokenId> ids(options.prompt_length);
        for (std::uint32_t i = 0; i < options.prompt_length; ++i) {
            ids[i] = TokenId((i * 37U + 11U) % 997U);
        }
        geometry.prompt_tokens = options.prompt_length;
        return loaded.prepare_tokens(std::move(ids));
    }();

    RequestOptions request;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.requested_output_tokens = options.generate;
    request.execution.allow_prefix_reuse      = false;
    request.stop.include_model_defaults       = false;
    const GenerationResult result             = loaded.generate(std::move(prepared), request);
    if (result.prompt.has_media != options.vision) {
        std::cerr << "FAIL: the result reports has_media=" << result.prompt.has_media << " for a "
                  << (options.vision ? "vision" : "text") << " prompt\n";
        return 1;
    }
    if (options.vision && result.prompt.prompt_tokens != geometry.prompt_tokens) {
        std::cerr << "FAIL: the prepared prompt reported " << geometry.prompt_tokens
                  << " tokens but the generation result reported " << result.prompt.prompt_tokens
                  << '\n';
        return 1;
    }
    if (options.vision && geometry.image_begin >= geometry.image_end) {
        std::cerr << "FAIL: the vision geometry has no image span\n";
        return 1;
    }
    if (result.reused_prompt_tokens != 0 || result.disk_resumed_prompt_tokens != 0 ||
        result.prefix_reuse_path != PrefixReusePath::Root) {
        std::cerr << "FAIL: prefix reuse was disabled but the result reports reused "
                  << result.reused_prompt_tokens << " (disk " << result.disk_resumed_prompt_tokens
                  << ")\n";
        return 1;
    }
    if (options.draft_tokens > 0) {
        if (!result.speculative.enabled ||
            result.speculative.backend != SpeculativeBackend::DFlash2 ||
            result.speculative.rounds == 0 || result.speculative.drafted_tokens == 0) {
            std::cerr << "FAIL: DFlash2 produced no verification rounds (enabled "
                      << result.speculative.enabled << ", backend "
                      << static_cast<int>(result.speculative.backend) << ", rounds "
                      << result.speculative.rounds << ", drafted "
                      << result.speculative.drafted_tokens << ")\n";
            return 1;
        }
    }
    write_result(options.out, options, result, geometry);
    std::cout << "prompt " << result.prompt.prompt_tokens << " | generated "
              << result.generated_token_ids.size() << " | finish "
              << static_cast<int>(result.finish_reason) << " | spec rounds "
              << result.speculative.rounds << " accepted " << result.speculative.accepted_tokens
              << '\n';
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        Options options;
        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) { throw std::invalid_argument(arg + " needs a value"); }
                return argv[++i];
            };
            if (arg == "--artifact") {
                options.artifact = next();
            } else if (arg == "--out") {
                options.out = next();
            } else if (arg == "--require-p2p") {
                options.require_p2p = true;
            } else if (arg == "--no-tp-p2p") {
                options.no_tp_p2p = true;
            } else if (arg == "--prefill-chunk") {
                options.prefill_chunk = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--prompt-length") {
                options.prompt_length = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--generate") {
                options.generate = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--draft-tokens") {
                options.draft_tokens = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--vision") {
                options.vision = true;
            } else if (arg == "--require-sliced-image") {
                options.require_sliced_image = true;
            } else {
                std::cerr << "usage: --artifact PATH --out FILE (--require-p2p|--no-tp-p2p) "
                             "--prefill-chunk N --prompt-length N --generate N [--draft-tokens K] "
                             "[--vision] [--require-sliced-image]\n";
                return 2;
            }
        }
        if (options.artifact.empty()) {
            std::cout << "SKIP: supply --artifact (a Glimmer artifact)\n";
            return 77;
        }
        if (options.require_p2p == options.no_tp_p2p || options.out.empty() ||
            options.prefill_chunk == 0 || options.generate == 0 ||
            (!options.vision && options.prompt_length == 0) ||
            (options.require_sliced_image && !options.vision)) {
            throw std::invalid_argument(
                "need one arm, --prefill-chunk, --generate, --out, (without --vision) "
                "--prompt-length, and --require-sliced-image only with --vision");
        }
        const int rc = run(options);
        if (rc == 0) { std::cout << "OK glimmer engine transport driver\n"; }
        return rc;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
