// Mistral 5 Engine driver: greedy generation from fixed token ids through the public Engine, and
// the comparison against a reference greedy JSON.
//
//   ninfer_mistral5_engine_driver --ids FILE [--artifact ART] [--tp 1|2] [--max-new N]
//       [--spec off|mtp] [--draft-tokens K] [--chunk N] [--context N] [--concurrency N]
//       [--no-cuda-graph] [--reuse-prefix] [--repeat R] [--reference GREEDY.json]
//       [--margin M] [--memory] [--out F] [--experts offload|mapped|resident]
//       [--expert-slots N] [--stream-min-tokens N] [--ring-slots N] [--prompt-chunk N]
//       [--pass-chunks N] [--kv-ram-active] [--kv-ram-region-tokens N] [--kv-ram-cache-blocks N]
//       [--adaptive-draft N] [--freeze-experts] [--sampled SEED]
//
// FILE: a reference prompt ({"ids": [...]}), a greedy reference ({"prompt_ids": [...]}) or
// whitespace-separated ids. ART defaults to NINFER_TEST_M5_ARTIFACT. One JSON line per run:
// timings, decode tok/s, MTP rounds and acceptance per draft position, the generated ids.
// --reference GREEDY.json (its prompt_ids are the prompt and its generated_ids the expected
// continuation, --max-new defaults to their count): the first step where the Engine's tokens
// differ and the reference's top-1/top-2 margin there; the run passes when the tokens are equal
// or the first divergence is at a margin below --margin (default 0.3). --memory prints the
// Engine's MemorySummary (KV payload, sequence state, workspace). --experts, --expert-slots,
// --stream-min-tokens, --ring-slots, --prompt-chunk, --pass-chunks, --cpu-threads,
// --stream-host on|off and --stream-cost EXPERT_US,TOKEN_US,LINK_US set the routed-expert options
// (RoutedExpertOptions backend, slots_per_layer, stream_min_tokens, stream_ring_slots,
// prompt_chunk, prompt_pass_chunks, cpu_threads, stream_cpu_tail, stream_cpu_expert_us /
// stream_cpu_token_us / stream_link_us); --stream-host on without --stream-cost takes Mistral 5's
// measured costs 60,24,124 (the host share is off at the Engine's default costs). --kv-ram-active
// keeps the K/V in RAM (EngineOptions::kv_ram_active, with its region and cache sizes).
// --freeze-experts fixes the residency (ValidationOptions::expert_freeze): with the same
// --expert-slots two builds place the experts alike, and equal arithmetic gives equal tokens.
// --sampled follows every greedy run with one at temperature 1, its seed SEED plus the repeat.
// Exit: 0 pass, 1 fail, 77 no artifact or no CUDA device.
#include "ninfer/engine.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct Reference {
    std::vector<ninfer::TokenId> prompt, generated;
    std::vector<double> margins;
};

// Prompt ids of FILE, and with a greedy reference its continuation and margins.
Reference read_ids(const std::string& path) {
    std::ifstream in(path);
    if (!in) { throw std::runtime_error("cannot read " + path); }
    const std::string text{std::istreambuf_iterator<char>(in), {}};
    Reference out;
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first != std::string::npos && text[first] == '{') {
        const auto json = nlohmann::json::parse(text);
        const char* key = json.contains("prompt_ids") ? "prompt_ids" : "ids";
        out.prompt      = json.at(key).get<std::vector<ninfer::TokenId>>();
        if (json.contains("generated_ids")) {
            out.generated = json.at("generated_ids").get<std::vector<ninfer::TokenId>>();
            for (const auto& step : json.value("steps", nlohmann::json::array())) {
                out.margins.push_back(step.value("margin", 0.0));
            }
        }
    } else {
        std::istringstream words(text);
        for (long long id = 0; words >> id;) {
            out.prompt.push_back(static_cast<ninfer::TokenId>(id));
        }
    }
    if (out.prompt.empty()) { throw std::runtime_error(path + " holds no prompt ids"); }
    return out;
}

void print_memory(const ninfer::Engine& engine) {
    const ninfer::MemorySummary m = engine.memory_summary();
    std::cerr << "memory: weights " << m.weights.capacity_bytes << " B, sequence "
              << m.sequence.capacity_bytes << " B, workspace " << m.workspace.capacity_bytes
              << " B, kv " << m.kv_capacity << " tokens (payload " << m.kv_payload_bytes << " B, "
              << (m.kv_capacity != 0 ? m.kv_payload_bytes / m.kv_capacity : 0)
              << " B/token), graphs allowance " << m.cuda_graph_allowance_bytes
              << " B, reservation " << m.runtime_reservation_bytes << " B, after startup "
              << m.available_after_startup_bytes << " B, prefill chunk " << m.prefill_chunk
              << " (base " << m.base_prefill_chunk << "), expert slots " << m.routed_expert_slots
              << " per layer (" << m.routed_expert_pool_bytes << " B)\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string artifact, ids_path, reference_path, out_path;
        int tp                = 1;
        std::uint32_t max_new = 0;
        std::uint32_t drafts  = 0;
        std::uint32_t chunk   = 0;
        std::uint32_t context = 0;
        std::uint32_t lanes   = 1;
        std::uint32_t repeat  = 1;
        double margin         = 0.3;
        bool graphs           = true;
        bool reuse            = false;
        bool memory           = false;
        bool mtp              = false;
        bool freeze           = false;
        std::uint32_t window  = 0;
        std::optional<std::uint64_t> sampled;
        std::optional<ninfer::RoutedExpertBackend> backend;
        std::optional<std::uint32_t> expert_slots, stream_min_tokens, ring_slots, prompt_chunk;
        std::optional<std::uint32_t> pass_chunks, cpu_threads;
        std::optional<bool> host_share;
        std::optional<std::array<float, 3>> stream_cost;
        bool kv_ram                        = false;
        std::uint32_t kv_ram_region_tokens = 0, kv_ram_cache_blocks = 0;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg = argv[i];
            const auto next            = [&]() -> std::string {
                if (i + 1 >= argc) {
                    throw std::invalid_argument(std::string(arg) + " needs a value");
                }
                return argv[++i];
            };
            if (arg == "--artifact") {
                artifact = next();
            } else if (arg == "--ids") {
                ids_path = next();
            } else if (arg == "--reference") {
                reference_path = next();
            } else if (arg == "--out") {
                out_path = next();
            } else if (arg == "--tp") {
                tp = std::stoi(next());
            } else if (arg == "--max-new") {
                max_new = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--spec") {
                const std::string spec = next();
                if (spec != "off" && spec != "mtp") {
                    throw std::invalid_argument("--spec off|mtp");
                }
                mtp = spec == "mtp";
            } else if (arg == "--draft-tokens") {
                drafts = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--chunk") {
                chunk = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--context") {
                context = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--concurrency") {
                lanes = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--repeat") {
                repeat = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--margin") {
                margin = std::stod(next());
            } else if (arg == "--adaptive-draft") {
                window = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--freeze-experts") {
                freeze = true;
            } else if (arg == "--sampled") {
                sampled = std::stoull(next());
            } else if (arg == "--no-cuda-graph") {
                graphs = false;
            } else if (arg == "--reuse-prefix") {
                reuse = true;
            } else if (arg == "--memory") {
                memory = true;
            } else if (arg == "--experts") {
                const std::string name = next();
                if (name == "offload") {
                    backend = ninfer::RoutedExpertBackend::Offload;
                } else if (name == "mapped") {
                    backend = ninfer::RoutedExpertBackend::Mapped;
                } else if (name == "resident") {
                    backend = ninfer::RoutedExpertBackend::Resident;
                } else {
                    throw std::invalid_argument("--experts offload|mapped|resident");
                }
            } else if (arg == "--expert-slots") {
                expert_slots = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--stream-min-tokens") {
                stream_min_tokens = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--ring-slots") {
                ring_slots = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--prompt-chunk") {
                prompt_chunk = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--pass-chunks") {
                pass_chunks = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--cpu-threads") {
                cpu_threads = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--stream-host") {
                const std::string value = next();
                if (value != "on" && value != "off") {
                    throw std::invalid_argument("--stream-host on|off");
                }
                host_share = value == "on";
            } else if (arg == "--stream-cost") {
                // host us per expert, host us per routed token, link us per copied expert
                std::array<float, 3> cost{};
                std::istringstream fields(next());
                char comma = 0;
                if (!(fields >> cost[0] >> comma >> cost[1] >> comma >> cost[2])) {
                    throw std::invalid_argument("--stream-cost EXPERT_US,TOKEN_US,LINK_US");
                }
                stream_cost = cost;
            } else if (arg == "--kv-ram-active") {
                kv_ram = true;
            } else if (arg == "--kv-ram-region-tokens") {
                kv_ram_region_tokens = static_cast<std::uint32_t>(std::stoul(next()));
            } else if (arg == "--kv-ram-cache-blocks") {
                kv_ram_cache_blocks = static_cast<std::uint32_t>(std::stoul(next()));
            } else {
                throw std::invalid_argument("unknown option " + std::string(arg));
            }
        }
        if (artifact.empty()) {
            if (const char* env = std::getenv("NINFER_TEST_M5_ARTIFACT"); env != nullptr) {
                artifact = env;
            }
        }
        if (artifact.empty()) {
            std::cout << "skip: no --artifact and NINFER_TEST_M5_ARTIFACT is not set\n";
            return 77;
        }
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < tp) {
            std::cout << "skip: tp " << tp << " needs " << tp << " CUDA device(s)\n";
            return 77;
        }
        if (ids_path.empty() && reference_path.empty()) {
            throw std::invalid_argument("--ids or --reference is required");
        }
        const Reference reference = read_ids(reference_path.empty() ? ids_path : reference_path);
        if (max_new == 0) { max_new = static_cast<std::uint32_t>(reference.generated.size()); }
        if (max_new == 0) { throw std::invalid_argument("--max-new is required"); }
        if (mtp && drafts == 0) { drafts = 3; }

        ninfer::EngineOptions options;
        options.artifact_path   = artifact;
        options.purpose         = ninfer::EnginePurpose::Generation;
        options.tp              = tp;
        options.devices         = tp == 2 ? std::vector<int>{0, 1} : std::vector<int>{0};
        options.kv_cache        = ninfer::KvCacheStorage::BFloat16;
        options.use_cuda_graph  = graphs;
        options.max_concurrency = lanes;
        options.max_context =
            context != 0 ? context
                         : static_cast<std::uint32_t>(
                               (reference.prompt.size() + max_new + 1 + drafts + 127) / 128 * 128);
        options.kv_capacity =
            ninfer::KvCapacityPolicy::explicit_capacity(options.max_context * lanes);
        if (chunk != 0) { options.prefill_chunk = chunk; }
        if (backend) { options.routed_experts.backend = *backend; }
        if (expert_slots) { options.routed_experts.slots_per_layer = *expert_slots; }
        if (stream_min_tokens) {
            options.routed_experts.stream_min_tokens     = *stream_min_tokens;
            options.routed_experts.stream_min_tokens_set = true;
        }
        if (ring_slots) { options.routed_experts.stream_ring_slots = *ring_slots; }
        if (prompt_chunk) { options.routed_experts.prompt_chunk = *prompt_chunk; }
        if (pass_chunks) { options.routed_experts.prompt_pass_chunks = *pass_chunks; }
        if (cpu_threads) { options.routed_experts.cpu_threads = *cpu_threads; }
        if (host_share) { options.routed_experts.stream_cpu_tail = *host_share; }
        if (host_share && *host_share && !stream_cost) {
            stream_cost = std::array<float, 3>{60.0F, 24.0F, 124.0F};
        }
        if (stream_cost) {
            options.routed_experts.stream_cpu_expert_us = (*stream_cost)[0];
            options.routed_experts.stream_cpu_token_us  = (*stream_cost)[1];
            options.routed_experts.stream_link_us       = (*stream_cost)[2];
        }
        options.context_cache.enabled = reuse;
        if (reuse && tp == 2) { // as ninfer-serve at tp 2: no Host tier on rank 1
            options.context_cache.host_state_slots       = 0;
            options.context_cache.host_kv_capacity_bytes = 0;
        }
        if (mtp) {
            options.speculative.backend         = ninfer::SpeculativeBackend::Mtp;
            options.speculative.draft_tokens    = drafts;
            options.speculative.adaptive_drafts = window;
        }
        if (freeze) {
            options.validation.enabled       = true;
            options.validation.expert_freeze = ninfer::ExpertResidencyFreeze::FreezeAll;
        }
        options.kv_ram_active        = kv_ram;
        options.kv_ram_region_tokens = kv_ram_region_tokens;
        options.kv_ram_cache_blocks  = kv_ram_cache_blocks;
        ninfer::Engine engine(options);
        if (memory) { print_memory(engine); }

        std::ofstream file;
        std::ostream* out = &std::cout;
        if (!out_path.empty()) {
            file.open(out_path);
            out = &file;
        }
        bool pass = true;
        for (std::uint32_t run = 0; run < repeat * (sampled ? 2U : 1U); ++run) {
            const bool drawn = sampled && run % 2U == 1U;
            ninfer::RequestOptions request;
            request.execution.requested_output_tokens = max_new;
            request.execution.allow_prefix_reuse      = reuse;
            request.execution.sampling.temperature    = drawn ? 1.0F : 0.0F;
            if (drawn) { request.execution.sampling.seed = *sampled + run / 2U; }
            request.execution.sampling.presence_penalty  = 0.0F;
            request.execution.sampling.frequency_penalty = 0.0F;
            request.stop.include_model_defaults          = false;
            request.output.raw                           = true;
            const auto start                             = std::chrono::steady_clock::now();
            const ninfer::GenerationResult result =
                engine.generate(engine.prepare_tokens(reference.prompt, reuse), request);
            const double wall =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            const auto& g    = result.generated_token_ids;
            const auto& spec = result.speculative;
            const double tokens_per_second =
                g.size() > 1 && result.timings.decode_seconds > 0
                    ? static_cast<double>(g.size() - 1) / result.timings.decode_seconds
                    : 0.0;
            *out << "{\"run\":" << run << ",\"sampled\":" << (drawn ? "true" : "false")
                 << ",\"tp\":" << tp << ",\"mtp\":" << (mtp ? drafts : 0)
                 << ",\"prompt_tokens\":" << reference.prompt.size()
                 << ",\"generated\":" << g.size() << ",\"reused\":" << result.reused_prompt_tokens
                 << ",\"prefill_seconds\":" << result.timings.prefill_seconds
                 << ",\"decode_seconds\":" << result.timings.decode_seconds
                 << ",\"wall_seconds\":" << wall
                 << ",\"decode_tokens_per_second\":" << tokens_per_second
                 << ",\"rounds\":" << spec.rounds << ",\"drafted\":" << spec.drafted_tokens
                 << ",\"accepted\":" << spec.accepted_tokens
                 << ",\"fallback_steps\":" << spec.fallback_steps << ",\"accepted_per_position\":[";
            for (std::size_t i = 0; i < spec.accepted_per_position.size(); ++i) {
                *out << (i ? "," : "") << spec.accepted_per_position[i];
            }
            *out << "],\"generated_ids\":[";
            for (std::size_t i = 0; i < g.size(); ++i) { *out << (i ? "," : "") << g[i]; }
            *out << "]}\n";
            out->flush();
            std::cerr << "generate[" << run << "]: " << g.size() << " tokens, prefill "
                      << result.timings.prefill_seconds << " s, decode " << tokens_per_second
                      << " tok/s";
            if (spec.rounds != 0) {
                std::cerr << ", rounds " << spec.rounds << ", accepted " << spec.accepted_tokens
                          << "/" << spec.drafted_tokens << ", per position [";
                for (std::size_t i = 0; i < spec.accepted_per_position.size(); ++i) {
                    std::cerr << (i ? " " : "") << spec.accepted_per_position[i];
                }
                std::cerr << "]";
            }
            std::cerr << '\n';
            if (drawn || reference.generated.empty()) { continue; }
            const std::size_t n = std::min(g.size(), reference.generated.size());
            std::size_t step    = 0;
            while (step < n && g[step] == reference.generated[step]) { ++step; }
            if (step == reference.generated.size() && g.size() >= step) {
                std::cout << "reference: identical over " << step << " tokens\n";
                continue;
            }
            const double at      = step < reference.margins.size() ? reference.margins[step] : -1.0;
            const bool explained = step < n && at >= 0.0 && at < margin;
            std::cout << "reference: first divergence at step " << step << " of "
                      << reference.generated.size() << " (engine "
                      << (step < g.size() ? std::to_string(g[step]) : std::string("-"))
                      << ", reference "
                      << (step < reference.generated.size()
                              ? std::to_string(reference.generated[step])
                              : std::string("-"))
                      << ", reference margin " << at << "): "
                      << (explained ? "near tie (margin < " + std::to_string(margin) + ")"
                                    : std::string("FAIL"))
                      << '\n';
            pass = pass && explained;
        }
        return pass ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
