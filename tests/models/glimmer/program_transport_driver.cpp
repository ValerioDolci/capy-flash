// Glimmer Program-level transport driver (separate from the raw Forward driver): loads a Glimmer
// artifact at tp 2, applies the peer-access policy before the model load, and constructs the
// execution through the production plan_sequence_layout and make_program_execution path. It never
// constructs a transport itself: the production ForwardExecution selects HostExchange without peer
// access and direct PeerLanes with it, and this driver asserts the published status matches the
// requested arm before running anything.
//
// The deterministic prompt is read by production ProgramExecution::prefill calls of --call-width
// columns (so widths at or above 768 slice and widths below it run whole), followed by a fixed
// greedy continuation (decode steps without a drafter, verification rounds with it). With --vision
// the prompt carries one synthetic image whose merged-token span straddles the 1,024-column slice
// boundary of a 2,048-token call; production vision chunks are prepared through start_vision and
// PrefillSession::prepare_chunk. The dump holds the generated tokens and three ProgramObservation
// checkpoints: immediately after prefill, after the first continuation step or verification round,
// and at the end. The metadata records every rank's KV/logit byte counts and the drafter's
// fed/materialized/pending frontiers so a missing observation fails the driver.
//
// Arms (fresh process each): --require-p2p enables direct peer access with the production entry
// point and returns 77 when the pair cannot establish it; --no-tp-p2p leaves peer access disabled
// as EngineOptions::allow_peer_access = false does before loading. Without --artifact, without two
// CUDA devices, or without the requested artifact component it skips (77).

#include "artifact/reader.h"
#include "core/device.h"
#include "models/glimmer/execution/forward.h"
#include "models/glimmer/execution/parameters.h"
#include "models/glimmer/load.h"
#include "models/glimmer/program/execution.h"
#include "models/glimmer/program/program_impl.h"
#include "models/require_peer_access.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace gl  = ninfer::models::glimmer;
namespace vis = ninfer::models::vision;

struct Options {
    std::filesystem::path artifact;
    std::filesystem::path out;
    bool require_p2p            = false;
    bool no_tp_p2p              = false;
    bool vision                 = false;
    bool require_sliced_image   = false;
    std::uint32_t prompt_length = 0;
    std::uint32_t call_width    = 0;
    std::uint32_t generate      = 0;
    std::uint32_t draft_tokens  = 0;
};

struct Geometry {
    std::uint32_t prompt_tokens         = 0;
    std::uint32_t image_begin           = 0;
    std::uint32_t image_end             = 0;
    std::uint32_t calls                 = 0;
    std::uint32_t sliced_calls          = 0;
    std::uint32_t image_slice_crossings = 0;
};

template <class T>
void write_pod(std::ofstream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

void write_block(std::ofstream& out, const std::vector<std::uint8_t>& bytes) {
    const std::uint64_t size = bytes.size();
    write_pod(out, size);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(size));
}

void write_observation(std::ofstream& out, std::uint32_t tag,
                       const gl::detail::ProgramObservation& observation) {
    write_pod(out, tag);
    write_pod(out, observation.kv_rank_bytes);
    write_pod(out, observation.logits_rank_bytes);
    write_pod(out, observation.drafter_fed);
    write_pod(out, observation.drafter_material_frontier);
    write_pod(out, observation.drafter_pending_columns);
    write_block(out, observation.kv);
    write_block(out, observation.logits);
    write_block(out, observation.drafter);
}

void write_dump(const std::filesystem::path& path, const Options& options, const Geometry& geometry,
                const std::vector<TokenId>& tokens, std::uint64_t rounds, std::uint64_t accepted,
                const std::array<gl::detail::ProgramObservation, 3>& checkpoints) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) { throw std::runtime_error("cannot write " + path.string()); }
    const std::uint32_t version = 2;
    write_pod(out, version);
    write_pod(out, static_cast<std::uint8_t>(options.vision));
    write_pod(out, geometry.prompt_tokens);
    write_pod(out, geometry.image_begin);
    write_pod(out, geometry.image_end);
    const std::uint64_t token_count = tokens.size();
    write_pod(out, token_count);
    for (const TokenId token : tokens) { write_pod(out, token); }
    write_pod(out, rounds);
    write_pod(out, accepted);
    for (std::size_t i = 0; i < checkpoints.size(); ++i) {
        write_observation(out, static_cast<std::uint32_t>(i), checkpoints[i]);
    }
    if (!out) { throw std::runtime_error("cannot write " + path.string()); }
}

std::string status_text(const gl::TpTransportStatus& status) {
    return "eager='" + status.eager_transport + "' prefill='" + status.prefill_overlap +
           "' transport='" + status.transport + "'";
}

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

void require_kv_and_logits(const gl::detail::ProgramObservation& observation,
                           const std::string& what) {
    require(observation.kv_rank_bytes[0] > 0 && observation.kv_rank_bytes[1] > 0 &&
                observation.kv.size() ==
                    observation.kv_rank_bytes[0] + observation.kv_rank_bytes[1],
            what + ": missing rank KV bytes");
    require(observation.logits_rank_bytes[0] > 0 &&
                observation.logits.size() ==
                    observation.logits_rank_bytes[0] + observation.logits_rank_bytes[1],
            what + ": missing capped logits");
}

std::shared_ptr<const vis::Payload> make_payload(const gl::VisionConfig& config,
                                                 std::size_t patch_count) {
    auto payload            = std::make_shared<vis::Payload>();
    payload->patch_elements = patch_count * config.patch_features();
    payload->patches        = std::make_unique<std::uint16_t[]>(payload->patch_elements);
    for (std::size_t i = 0; i < payload->patch_elements; ++i) {
        const float value   = static_cast<float>((i * 37U) % 2001U) / 1000.0F - 1.0F;
        payload->patches[i] = vis::bf16_bits(value);
    }
    return payload;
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

    // Peer policy before any model loading: the direct arm calls the production enablement and
    // skips on a pair without it; the configured-off arm leaves peer_access false, as the Engine
    // does when allow_peer_access is false.
    ExecutionContext execution(std::vector<int>{0, 1});
    if (options.require_p2p) {
        const int skip = ninfer::test::require_direct_peer_access(execution);
        if (skip != 0) { return skip; }
        if (!execution.peer_access) {
            throw std::logic_error("direct peer access was not published on the execution");
        }
    } else {
        execution.peer_access = false;
    }

    auto plan =
        gl::plan_load(reader, models::LoadOptions{.vision      = options.vision,
                                                  .speculative = options.draft_tokens > 0
                                                                     ? SpeculativeBackend::DFlash2
                                                                     : SpeculativeBackend::None,
                                                  .tp          = 2,
                                                  .vision_rank = options.vision ? 1 : 0});
    auto model = gl::materialize_model(std::move(plan), execution);
    const gl::execution::Parameters parameters(*model, 0);
    auto peer = std::make_unique<const gl::execution::Parameters>(*model, 1);

    EngineOptions engine;
    engine.tp              = 2;
    engine.devices         = {0, 1};
    engine.max_context     = options.prompt_length + options.generate + options.draft_tokens + 64U;
    engine.max_concurrency = 1;
    engine.prefill_chunk   = options.call_width;
    engine.context_cache.enabled = false;
    engine.use_cuda_graph        = false;
    engine.kv_cache              = KvCacheStorage::BFloat16;
    engine.enable_vision         = options.vision;
    if (options.vision) { engine.vision_device = 1; }
    if (options.draft_tokens > 0) {
        engine.speculative.backend      = SpeculativeBackend::DFlash2;
        engine.speculative.draft_tokens = options.draft_tokens;
    }
    auto layout = gl::detail::plan_sequence_layout(parameters, peer.get(), engine);
    if (options.draft_tokens > 0) { layout.take_head_screen(); }
    auto run_execution =
        gl::detail::make_program_execution(parameters, peer.get(), layout, execution);

    const gl::TpTransportStatus status = run_execution->tp_transport();
    const std::string expected_eager =
        options.require_p2p ? "direct peer copies" : "pinned host exchange";
    const std::string expected_prefill =
        options.require_p2p ? "direct peer lanes + slices" : "pinned host lanes + slices";
    if (execution.peer_access != options.require_p2p || status.eager_transport != expected_eager ||
        status.prefill_overlap != expected_prefill || status.transport != expected_eager) {
        std::cerr << "FAIL: requested " << (options.require_p2p ? "direct" : "host")
                  << " arm, got peer_access=" << execution.peer_access << " " << status_text(status)
                  << '\n';
        return 1;
    }
    std::cout << "transport arm=" << (options.require_p2p ? "require-p2p" : "no-tp-p2p")
              << " peer_access=" << execution.peer_access << " " << status_text(status) << '\n';

    ResolvedSamplingParameters greedy;
    greedy.temperature = 0.0F;
    std::vector<TokenId> prompt(options.prompt_length);
    for (std::uint32_t i = 0; i < options.prompt_length; ++i) {
        prompt[i] = TokenId((i * 37U + 11U) % 997U);
    }

    Geometry geometry;
    geometry.prompt_tokens = static_cast<std::uint32_t>(prompt.size());
    std::vector<vis::Item> items;
    std::vector<std::shared_ptr<const vis::Payload>> payloads;
    std::unique_ptr<vis::PrefillSession> vision_session;
    if (options.vision) {
        const gl::VisionConfig& config   = *parameters.model.config().vision;
        constexpr std::size_t kImageSide = 16; // 256 patches, 64 merged tokens
        const std::uint32_t image_begin  = 1000;
        const std::size_t image_tokens   = kImageSide * kImageSide / 4;
        require(options.prompt_length >= image_begin + image_tokens,
                "vision prompt is shorter than the image span");
        vis::Item item;
        item.grid.temporal = 1;
        item.grid.height   = static_cast<std::int32_t>(kImageSide);
        item.grid.width    = static_cast<std::int32_t>(kImageSide);
        item.patch_begin   = 0;
        item.patch_count   = kImageSide * kImageSide;
        item.token_spans.push_back({image_begin, image_tokens});
        for (std::size_t i = 0; i < item.content_digest.size(); ++i) {
            item.content_digest[i] = static_cast<std::uint8_t>(i * 13U + 7U);
        }
        geometry.image_begin = image_begin;
        geometry.image_end   = image_begin + static_cast<std::uint32_t>(image_tokens);
        items.push_back(std::move(item));
        payloads.push_back(make_payload(config, items[0].patch_count));
        vision_session = run_execution->start_vision(items, payloads, prompt.size(),
                                                     vis::suffix_uses(items, 0, false));
    }

    std::array<gl::detail::ProgramObservation, 3> checkpoints;
    std::uint32_t tag = 0;
    std::vector<TokenId> generated;
    std::uint32_t executed = 0;
    run_execution->reset(0);
    for (std::size_t first = 0; first < prompt.size();) {
        const std::uint32_t nominal =
            options.vision
                ? std::min<std::uint32_t>(options.call_width, gl::detail::kSharedPrefillTokens)
                : options.call_width;
        std::uint32_t width =
            std::min<std::uint32_t>(nominal, static_cast<std::uint32_t>(prompt.size() - first));
        std::optional<vis::Chunk> image;
        if (vision_session) {
            image = vision_session->prepare_chunk(static_cast<std::uint32_t>(first), nominal);
            width = static_cast<std::uint32_t>(image->length);
        }
        const gl::execution::PrefillSlices slices =
            gl::execution::prefill_slices(static_cast<std::int32_t>(width));
        ++geometry.calls;
        if (slices.count > 1) {
            ++geometry.sliced_calls;
            std::uint32_t offset = 0;
            for (std::int32_t s = 0; s < slices.count; ++s) {
                const std::uint32_t columns =
                    static_cast<std::uint32_t>(slices.columns(s, static_cast<std::int32_t>(width)));
                if (s + 1 < slices.count) {
                    const std::uint32_t boundary =
                        static_cast<std::uint32_t>(first) + offset + columns;
                    if (options.vision && geometry.image_begin < boundary &&
                        boundary < geometry.image_end && geometry.image_end <= first + width &&
                        geometry.image_begin >= first) {
                        ++geometry.image_slice_crossings;
                    }
                }
                offset += columns;
            }
        }
        const bool ends   = first + width == prompt.size();
        const auto chosen = run_execution->prefill(
            0, std::span<const TokenId>(prompt).subspan(first, width),
            static_cast<std::uint32_t>(first), ends ? &greedy : nullptr, image ? &*image : nullptr,
            nullptr, nullptr, options.prompt_length, width);
        if (vision_session) {
            vision_session->release_encoded_payloads();
            if (image && image->item && payloads[*image->item]) {
                throw std::runtime_error("an image payload outlived its chunk");
            }
            if (ends) {
                vision_session->retire_handoff();
                vision_session.reset();
            }
        }
        first += width;
        executed = static_cast<std::uint32_t>(first);
        if (chosen) { generated.push_back(*chosen); }
    }
    if (generated.empty()) { throw std::runtime_error("prefill returned no token"); }
    if (options.vision &&
        std::any_of(payloads.begin(), payloads.end(), [](const auto& p) { return p; })) {
        throw std::runtime_error("an image payload outlived the prefill");
    }
    require(!options.vision || !vision_session, "the vision session outlived the prompt");
    if (options.require_sliced_image) {
        require(options.vision, "--require-sliced-image needs --vision");
        require(geometry.sliced_calls > 0 && geometry.image_slice_crossings > 0,
                "image rows do not cross a slice boundary in a sliced prompt call");
    }

    checkpoints[tag] = run_execution->observation(0);
    require_kv_and_logits(checkpoints[tag], "after prefill");
    if (options.draft_tokens > 0) {
        require(!checkpoints[tag].drafter.empty(), "after prefill: missing drafter context");
        require(checkpoints[tag].drafter_pending_columns == 0,
                "after prefill: the drafter must have no pending features");
        require(checkpoints[tag].drafter_material_frontier == options.prompt_length &&
                    checkpoints[tag].drafter_fed == options.prompt_length,
                "after prefill: the drafter context does not end at the prompt");
    } else {
        require(checkpoints[tag].drafter.empty(), "after prefill: unexpected drafter observation");
    }
    ++tag;

    std::uint64_t rounds = 0, accepted = 0;
    bool first_step = false;
    while (generated.size() < options.generate) {
        if (options.draft_tokens == 0) {
            const std::vector<TokenId> last{generated.back()};
            generated.push_back(run_execution->decode(0, last, executed, greedy, generated));
            executed += 1U;
        } else {
            const std::uint32_t remaining =
                options.generate - static_cast<std::uint32_t>(generated.size());
            const std::uint32_t most =
                std::min<std::uint32_t>(options.draft_tokens, remaining - 1U);
            const gl::detail::RoundRow row{
                .lane      = 0,
                .anchor    = generated.back(),
                .frontier  = executed,
                .extent    = most,
                .select    = &greedy,
                .generated = generated,
            };
            const std::vector<TokenId> licensed = run_execution->speculate({&row, 1}).front();
            if (licensed.empty() || licensed.size() > std::size_t(most) + 1U) {
                throw std::runtime_error("a round licensed an invalid token count");
            }
            generated.insert(generated.end(), licensed.begin(), licensed.end());
            executed += static_cast<std::uint32_t>(licensed.size());
            rounds += 1;
            accepted += licensed.size() - 1U;
        }
        if (!first_step) {
            first_step       = true;
            checkpoints[tag] = run_execution->observation(0);
            require_kv_and_logits(checkpoints[tag], "after first continuation");
            if (options.draft_tokens > 0) {
                const auto& observation = checkpoints[tag];
                require(observation.drafter_pending_columns > 0,
                        "after first round: missing pending drafter features");
                require(observation.drafter_material_frontier == options.prompt_length &&
                            observation.drafter_fed ==
                                options.prompt_length + observation.drafter_pending_columns,
                        "after first round: drafter frontiers do not match the round");
                require(!observation.drafter.empty() &&
                            observation.drafter.size() > checkpoints[0].drafter.size(),
                        "after first round: pending features are absent from the observation");
                require(observation.logits_rank_bytes[1] > 0,
                        "after first round: missing rank 1 capped logits");
            } else {
                require(checkpoints[tag].drafter.empty(),
                        "after first continuation: unexpected drafter observation");
            }
            ++tag;
        }
    }
    if (!first_step) { throw std::runtime_error("the fixed continuation did not run"); }
    checkpoints[tag] = run_execution->observation(0);
    require_kv_and_logits(checkpoints[tag], "after continuation");
    if (options.draft_tokens > 0) {
        require(!checkpoints[tag].drafter.empty(), "after continuation: missing drafter context");
    }
    ++tag;
    require(tag == checkpoints.size(), "wrong number of observation checkpoints");

    write_dump(options.out, options, geometry, generated, rounds, accepted, checkpoints);
    std::cout << "prompt " << geometry.prompt_tokens << " | call width " << options.call_width
              << " | calls " << geometry.calls << " | sliced calls " << geometry.sliced_calls;
    if (options.vision) {
        std::cout << " | image [" << geometry.image_begin << ',' << geometry.image_end
                  << ") crossings " << geometry.image_slice_crossings;
    }
    std::cout << " | " << generated.size() << " greedy tokens";
    if (options.draft_tokens > 0) {
        std::cout << " | " << rounds << " rounds, " << accepted << " accepted drafts";
    }
    std::cout << '\n';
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
            } else if (arg == "--vision") {
                options.vision = true;
            } else if (arg == "--require-sliced-image") {
                options.require_sliced_image = true;
            } else if (arg == "--prompt-length") {
                options.prompt_length = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--call-width") {
                options.call_width = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--generate") {
                options.generate = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--draft-tokens") {
                options.draft_tokens = static_cast<std::uint32_t>(std::stoul(next()));
            } else {
                std::cerr << "usage: --artifact PATH --out FILE (--require-p2p|--no-tp-p2p) "
                             "--prompt-length N --call-width N --generate N [--draft-tokens K] "
                             "[--vision] [--require-sliced-image]\n";
                return 2;
            }
        }
        if (options.artifact.empty()) {
            std::cout << "SKIP: supply --artifact (a synthetic Glimmer artifact)\n";
            return 77;
        }
        if (options.require_p2p == options.no_tp_p2p || options.out.empty() ||
            options.prompt_length == 0 || options.call_width == 0 || options.generate < 2 ||
            (options.require_sliced_image && !options.vision)) {
            throw std::invalid_argument(
                "need one of --require-p2p/--no-tp-p2p, nonzero --prompt-length, --call-width, "
                "--generate (at least 2) and --out; --require-sliced-image needs --vision");
        }
        const int rc = run(options);
        if (rc == 0) { std::cout << "OK glimmer program transport driver\n"; }
        return rc;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
