// Glimmer decode from the captured CUDA Graphs against the same decode run eagerly: two Program
// executions over one loaded model, one with CUDA Graphs and one without, run the same prompts and
// the same sampled decode steps. After the prompts and after every step the KV state of every
// rank and the capped FP32 logits of the step must be the same bytes, and so the tokens. With
// --lanes B (2..8) B sequences share a page pool and every step is one call of B rows (the graph
// of B rows against the eager B-row forward). With --auto K (an artifact with the dflash2
// component, --spec auto with K drafts) the decode mixes rounds and ordinary steps that feed the
// drafter: a round, two steps, a round, K + 1 steps (more than a round's width pending, at most 16
// columns, caught up before the next round), again, greedy (the prompt's continuation repeats, so
// the rounds accept drafts); the rounds' licensed tokens must be the same too. With both, B up to 4
// sequences take their rounds and steps together, each at its own position. --kv k8v4 keeps the
// K/V of the global layers in K8V4.
// Usage: --artifact PATH [--tp 1|2] [--steps N] [--lanes B] [--auto K] [--kv bf16|k8v4]
//        [--require-p2p|--no-tp-p2p]; without an artifact it skips (77). --require-p2p applies the
// production peer-access entry point before loading and skips (77) when the pair cannot establish
// direct access; --no-tp-p2p exercises the configured-off route. At tp 2 both arms assert the
// selected eager/prefill transport and that captured decode uses the mailbox.

#include "artifact/reader.h"
#include "core/device.h"
#include "models/glimmer/execution/parameters.h"
#include "models/glimmer/load.h"
#include "models/glimmer/program/execution.h"
#include "models/glimmer/program/program_impl.h"
#include "models/glimmer/program/speculative/shape.h"
#include "models/require_peer_access.h"
#include "ninfer/ops/allreduce.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace gl = ninfer::models::glimmer;

// A context the warmup covers whole (prefill_chunk >= max_context), so every state byte the
// comparison reads was written by the same calls in both executions.
constexpr std::uint32_t kContext = 256;
constexpr std::uint32_t kPrompt  = 40;

// The first offset where two snapshots differ, or nothing.
std::optional<std::size_t> first_difference(const std::vector<std::uint8_t>& a,
                                            const std::vector<std::uint8_t>& b) {
    if (a.size() != b.size()) { return std::min(a.size(), b.size()); }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) { return i; }
    }
    return std::nullopt;
}

int run(const std::filesystem::path& path, int tp, std::uint32_t steps, std::uint32_t lanes,
        std::uint32_t K, KvCacheStorage kv, bool require_p2p, bool no_tp_p2p) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < tp) {
        std::cout << "SKIP: needs " << tp << " CUDA devices\n";
        return 77;
    }
    artifact::Reader reader(path);
    if (K > 0 && !reader.directory().components.contains("dflash2")) {
        std::cout << "SKIP: the artifact has no dflash2 component\n";
        return 77;
    }
    auto plan =
        gl::plan_load(reader, models::LoadOptions{.speculative = K > 0 ? SpeculativeBackend::Auto
                                                                       : SpeculativeBackend::None,
                                                  .tp          = tp});
    std::vector<int> ids;
    for (int device = 0; device < tp; ++device) { ids.push_back(device); }
    ExecutionContext execution(ids);
    if (tp == 2) {
        if (require_p2p) {
            const int skip = test::require_direct_peer_access(execution);
            if (skip != 0) { return skip; }
        } else if (no_tp_p2p) {
            execution.peer_access = false;
        } else {
            execution.peer_access = ops::enable_peer_access(execution);
        }
    }
    auto model = gl::materialize_model(std::move(plan), execution);
    const gl::execution::Parameters parameters(*model, 0);
    std::unique_ptr<const gl::execution::Parameters> peer;
    if (tp == 2) { peer = std::make_unique<const gl::execution::Parameters>(*model, 1); }

    EngineOptions options;
    options.tp                    = tp;
    options.max_context           = kContext;
    options.max_concurrency       = lanes;
    options.prefill_chunk         = kContext;
    options.context_cache.enabled = false;
    options.use_cuda_graph        = true;
    options.kv_cache              = kv;
    if (K > 0) {
        options.speculative.backend      = SpeculativeBackend::Auto;
        options.speculative.draft_tokens = K;
    }
    // More than one lane: a pool of every lane's pages, as create_program sets it.
    const std::uint32_t pool = lanes > 1 ? lanes * (kContext / 64) : 0;
    auto graph_layout        = gl::detail::plan_sequence_layout(parameters, peer.get(), options);
    options.use_cuda_graph   = false;
    auto eager_layout        = gl::detail::plan_sequence_layout(parameters, peer.get(), options);
    graph_layout.pool_pages  = pool;
    eager_layout.pool_pages  = pool;
    auto graph =
        gl::detail::make_program_execution(parameters, peer.get(), graph_layout, execution);
    auto eager =
        gl::detail::make_program_execution(parameters, peer.get(), eager_layout, execution);
    if (tp == 2) {
        const std::string expected_eager =
            execution.peer_access ? "direct peer copies" : "pinned host exchange";
        const std::string expected_prefill =
            execution.peer_access ? "direct peer lanes + slices" : "pinned host lanes + slices";
        const gl::TpTransportStatus graph_status = graph->tp_transport();
        const gl::TpTransportStatus eager_status = eager->tp_transport();
        if (graph_status.transport != "mailbox" || graph_status.eager_transport != expected_eager ||
            graph_status.prefill_overlap != expected_prefill ||
            eager_status.transport != expected_eager ||
            eager_status.prefill_overlap != expected_prefill) {
            std::cerr << "FAIL: transport status does not match peer_access="
                      << execution.peer_access << ": graph transport='" << graph_status.transport
                      << "' eager='" << graph_status.eager_transport << "' prefill='"
                      << graph_status.prefill_overlap << "', eager transport='"
                      << eager_status.transport << "' prefill='" << eager_status.prefill_overlap
                      << "'\n";
            return 1;
        }
    }

    // Sampled, so both paths bring the capped FP32 logits to the Host (greedy with --auto).
    ResolvedSamplingParameters sampling;
    sampling.temperature = K > 0 ? 0.0F : 0.8F;
    sampling.seed        = 7;
    int failures         = 0;
    const auto check     = [&](const char* what, std::uint32_t step) {
        const auto difference = first_difference(graph->snapshot(0), eager->snapshot(0));
        if (difference) {
            std::cerr << what << " " << step << ": graph and eager differ at byte " << *difference
                      << '\n';
            ++failures;
        }
    };
    std::vector<std::vector<TokenId>> generated(lanes);
    for (std::uint32_t lane = 0; lane < lanes; ++lane) {
        std::vector<TokenId> prompt(kPrompt);
        for (std::uint32_t i = 0; i < kPrompt; ++i) {
            prompt[i] = TokenId((i * 37U + 11U + lane * 101U) % 997U);
        }
        for (auto* run : {graph.get(), eager.get()}) {
            run->reset(lane);
            if (lanes > 1 && !run->map_lane(lane, kContext)) {
                std::cerr << "the pool cannot map lane " << lane << '\n';
                return 1;
            }
        }
        const auto first_graph = graph->prefill(lane, prompt, 0, &sampling);
        const auto first_eager = eager->prefill(lane, prompt, 0, &sampling);
        check("prompt", lane);
        if (!first_graph || !first_eager || *first_graph != *first_eager) {
            std::cerr << "prompt " << lane << ": the first tokens differ\n";
            return 1;
        }
        generated[lane].push_back(*first_graph);
    }
    std::vector<std::uint32_t> rows(lanes);
    std::iota(rows.begin(), rows.end(), 0U);
    std::uint32_t rounds = 0, accepted = 0;
    std::vector<std::uint32_t> positions(lanes, kPrompt);
    const auto room = [&] {
        return *std::max_element(positions.begin(), positions.end()) + K + 1U < kContext;
    };
    for (std::uint32_t step = 0; step < steps && room(); ++step) {
        std::vector<TokenId> from_graph, from_eager;
        const std::uint32_t phase = K > 0 ? step % (K + 5U) : 1U;
        if (phase == 0 || phase == 3) {
            const std::uint32_t extent = gl::speculative::round_drafts(K, lanes);
            std::vector<gl::detail::RoundRow> round;
            for (std::uint32_t lane = 0; lane < lanes; ++lane) {
                round.push_back({.lane      = lane,
                                 .anchor    = generated[lane].back(),
                                 .frontier  = positions[lane],
                                 .extent    = extent,
                                 .select    = &sampling,
                                 .generated = generated[lane]});
            }
            const auto licensed = graph->speculate(round);
            const auto same     = licensed == eager->speculate(round);
            check("round", step);
            if (!same) {
                std::cerr << "round " << step
                          << ": the licensed tokens of graph and eager differ\n";
                ++failures;
            }
            if (failures != 0) { break; }
            ++rounds;
            for (std::uint32_t lane = 0; lane < lanes; ++lane) {
                accepted += std::uint32_t(licensed[lane].size()) - 1U;
                positions[lane] += std::uint32_t(licensed[lane].size());
                generated[lane].insert(generated[lane].end(), licensed[lane].begin(),
                                       licensed[lane].end());
            }
            continue;
        }
        if (lanes == 1) {
            const std::vector<TokenId> token{generated[0].back()};
            from_graph.push_back(graph->decode(0, token, positions[0], sampling, generated[0]));
            from_eager.push_back(eager->decode(0, token, positions[0], sampling, generated[0]));
        } else {
            std::vector<TokenId> tokens;
            std::vector<const ResolvedSamplingParameters*> select(lanes, &sampling);
            std::vector<std::span<const TokenId>> history;
            for (std::uint32_t lane = 0; lane < lanes; ++lane) {
                tokens.push_back(generated[lane].back());
                history.emplace_back(generated[lane]);
            }
            from_graph = graph->decode_rows(rows, tokens, positions, select, history);
            from_eager = eager->decode_rows(rows, tokens, positions, select, history);
        }
        check("decode step", step);
        if (from_graph != from_eager) {
            std::cerr << "decode step " << step << ": the tokens of graph and eager differ\n";
            ++failures;
        }
        if (failures != 0) { break; }
        for (std::uint32_t lane = 0; lane < lanes; ++lane) {
            generated[lane].push_back(from_graph[lane]);
            positions[lane] += 1U;
        }
    }
    std::printf(
        "tp %d, %u lane(s): %zu tokens of %u rounds (%u drafts accepted) and ordinary steps "
        "compared (state %zu bytes per snapshot)\n",
        tp, lanes, generated[0].size() - 1U, rounds, accepted, graph->snapshot(0).size());
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path path;
        int tp              = 2;
        std::uint32_t steps = 24, lanes = 1, K = 0;
        auto kv          = KvCacheStorage::BFloat16;
        bool require_p2p = false, no_tp_p2p = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            if (arg == "--artifact" && i + 1 < argc) {
                path = argv[++i];
            } else if (arg == "--tp" && i + 1 < argc) {
                tp = std::stoi(argv[++i]);
            } else if (arg == "--steps" && i + 1 < argc) {
                steps = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            } else if (arg == "--lanes" && i + 1 < argc) {
                lanes = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            } else if (arg == "--auto" && i + 1 < argc) {
                K = static_cast<std::uint32_t>(std::stoul(argv[++i]));
            } else if (arg == "--kv" && i + 1 < argc) {
                if (std::string_view(argv[++i]) == "k8v4") {
                    kv = KvCacheStorage::Fp8KeyNvfp4Value;
                }
            } else if (arg == "--require-p2p") {
                require_p2p = true;
            } else if (arg == "--no-tp-p2p") {
                no_tp_p2p = true;
            } else {
                std::cerr << "usage: --artifact PATH [--tp 1|2] [--steps N] [--lanes B] [--auto "
                             "K] [--kv bf16|k8v4] [--require-p2p|--no-tp-p2p]\n";
                return 2;
            }
        }
        if (path.empty()) {
            std::cout << "SKIP: supply --artifact (a Glimmer artifact)\n";
            return 77;
        }
        if (require_p2p && no_tp_p2p) {
            throw std::invalid_argument("--require-p2p and --no-tp-p2p are exclusive");
        }
        if ((require_p2p || no_tp_p2p) && tp != 2) {
            throw std::invalid_argument("--require-p2p and --no-tp-p2p require --tp 2");
        }
        if (lanes == 0 || lanes > 8) { throw std::invalid_argument("--lanes takes 1..8"); }
        if (K > 15 || (K > 0 && lanes > gl::speculative::kMaxRows)) {
            throw std::invalid_argument("--auto takes 1..15, at up to 4 lanes");
        }
        const int failures = run(path, tp, steps, lanes, K, kv, require_p2p, no_tp_p2p);
        if (failures == 77) { return 77; }
        std::cout << (failures ? "FAIL" : "OK") << " glimmer decode graph against eager, tp " << tp
                  << ", lanes " << lanes << '\n';
        return failures ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
