// Mistral 5 MTP rounds through the public Engine (NINFER_TEST_M5_ARTIFACT: an artifact with the
// mtp component, synthetic or real). Skips (77) without it or with fewer CUDA devices than --tp.
//
// Oracle: the no-draft route. EngineOptions::validation.mtp_no_drafts runs every round with extent
// 0 (the anchor
// alone, through the same verification, GDP record fold and MTP alignment), so with greedy
// sampling an MTP run must produce exactly its tokens whatever the drafts were; a difference is a
// rollback bug (GDP replay fold, DSA re-append, the carried x_final). The expert residency is
// frozen (validation.expert_freeze = FreezeAll, with validation.enabled) so that both runs place
// every expert on the same side. A third run takes its drafts from the no-draft output
// (validation.mtp_oracle): every round is fully accepted.
//   1. exactness: MTP == no-draft == oracle drafts; the oracle accepts every draft and its last
//      round has extent 0 (one token of budget left: a forced fallback round). The acceptance per
//      draft position of the MTP run is printed.
//   2. a cancelled row: two concurrent MTP requests, one cancelled while the other decodes; the
//      survivor finishes its budget, and a request decoded afterwards on the same Engine equals the
//      same request on a fresh Engine (no state of the cancelled lane leaks).
//   3. continuation through the MTP prefix-reuse bridge: a raw-token turn, then a second turn
//      extending it (answer and new tokens) and one repeating the turn's ledger resume the private
//      endpoint; each equals its no-draft control.
//   4. a chat template file is refused before the artifact loads.
//   5. at tp 2 a prompt makes no direct copy between the GPUs with the K/V in RAM, whose elastic
//      expert slots a peer cannot address, nor on a pair without peer access.
//   6. prompt lookup: over a text that repeats, rounds of one row keep more drafts than a window of
//      8 columns holds (the windows of 16 and 32), and the tokens are those of the MTP run. Without
//      the validation hooks, which turn the lookup off; the repeated text leaves no near tie for
//      the expert residency to decide. Only on a model that goes on with the text, as the released
//      one does and a synthetic one does not.
//   7. the output head's screen: a run at temperature 1 has the tokens of the same run with a round
//      log, whose rounds compute every logit. At temperature 0 this is 1: its controls compute
//      every logit, the MTP run those that can win.
//   8. the experts of the Text layers on the GPUs alone (RoutedExpertOptions::exclusive_layers):
//      MTP rounds give the no-draft tokens of the resident backend, which runs every expert there
//      too, and their banks leave the RAM. With the K/V in RAM, whose elastic slots those layers
//      do not use, the first layer alone: MTP == no-draft.
//
// Usage: ninfer_mistral5_mtp_engine_test [--artifact ART] [--tp 1|2] [--kv-ram 0|1]
// (--kv-ram 1: the K/V in RAM, EngineOptions::kv_ram_active).
#include "ninfer/engine.h"

#include <cuda_runtime.h>

#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {

// The first 64 ids of the reference's synth320 prompt (tekken, BOS first): the synthetic and the
// real artifact share the vocabulary.
const std::vector<ninfer::TokenId> kIds = {
    1,     3969,   167552, 1507,  25820,  1656,  37764,  75153,  2265,  9285,  108959,
    1440,  144201, 4435,   91639, 124207, 32273, 1897,   1044,   17130, 13281, 194379,
    21734, 1440,   16453,  7511,  192075, 12750, 3573,   194139, 6248,  55613, 1506,
    21137, 211573, 1046,   1879,  15327,  47938, 142486, 148678, 2584,  1327,  58479,
    17234, 4770,   1327,   20940, 52419,  59422, 6755,   68314,  1452,  2884,  17973,
    4444,  3620,   1284,   1919,  1309,   1784,  1309,   1453,   1032,
};
constexpr std::uint32_t kDrafts = 3;
// 1 token from the prefill, then rounds of K+1 = 4 under oracle drafts: 1 + 4 * 10 = 41, so the
// 42nd token comes from a round with one token of budget left (extent 0).
constexpr std::uint32_t kOutput = 42;

int g_tp      = 1;
bool g_kv_ram = false;
int failures  = 0;
std::atomic<int> g_direct_copies{0};

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) { ++failures; }
}

std::string scratch_path(const std::string& stem) {
    const char* scratch              = std::getenv("NINFER_TEST_SCRATCH_DIR");
    const std::filesystem::path root = scratch != nullptr && *scratch
                                           ? std::filesystem::path(scratch)
                                           : std::filesystem::temp_directory_path();
    return (root / (stem + std::to_string(::getpid()))).string();
}

ninfer::EngineOptions options(const char* artifact, std::uint32_t lanes, bool reuse) {
    ninfer::EngineOptions o;
    o.artifact_path            = artifact;
    o.purpose                  = ninfer::EnginePurpose::Generation;
    o.tp                       = g_tp;
    o.devices                  = g_tp == 2 ? std::vector<int>{0, 1} : std::vector<int>{0};
    o.kv_cache                 = ninfer::KvCacheStorage::BFloat16;
    o.prefill_chunk            = 128;
    o.max_context              = 256;
    o.kv_capacity              = ninfer::KvCapacityPolicy::explicit_capacity(256 * lanes);
    o.max_concurrency          = lanes;
    o.context_cache.enabled    = reuse;
    o.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
    o.speculative.draft_tokens = kDrafts;
    o.kv_ram_active            = g_kv_ram;
    // The offload backend's residency fixed at initialization: an expert's value depends on
    // whether the GPU or the CPU runs it (order of the FP32 sums), and these checks compare
    // requests across rounds, requests and engines.
    o.validation.enabled       = true;
    o.validation.expert_freeze = ninfer::ExpertResidencyFreeze::FreezeAll;
    if (reuse && g_tp == 2) { // as ninfer-serve at tp 2: no Host tier on rank 1
        o.context_cache.host_state_slots       = 0;
        o.context_cache.host_kv_capacity_bytes = 0;
    }
    return o;
}

ninfer::RequestOptions greedy(std::uint32_t tokens, bool reuse = false) {
    ninfer::RequestOptions r;
    r.execution.requested_output_tokens = tokens;
    r.execution.allow_prefix_reuse      = reuse;
    r.execution.sampling.temperature    = 0.0F;
    r.stop.include_model_defaults       = false;
    r.output.raw                        = true;
    return r;
}

std::vector<ninfer::TokenId> prompt(std::size_t begin, std::size_t count) {
    return {kIds.begin() + static_cast<std::ptrdiff_t>(begin),
            kIds.begin() + static_cast<std::ptrdiff_t>(begin + count)};
}

ninfer::GenerationResult generate(ninfer::Engine& engine, const std::vector<ninfer::TokenId>& ids,
                                  std::uint32_t tokens) {
    return engine.generate(engine.prepare_tokens(ids, false), greedy(tokens));
}

ninfer::GenerationResult generate_once(const char* artifact,
                                       const std::vector<ninfer::TokenId>& ids,
                                       bool no_drafts                      = false,
                                       const std::filesystem::path& oracle = {}) {
    ninfer::EngineOptions o    = options(artifact, 1, false);
    o.validation.mtp_no_drafts = no_drafts;
    o.validation.mtp_oracle    = oracle;
    ninfer::Engine engine(o);
    return generate(engine, ids, kOutput);
}

void print(const char* label, const ninfer::GenerationResult& r) {
    const auto& s = r.speculative;
    std::printf("  %-28s %zu tokens, rounds %llu, drafted %llu, accepted %llu, fallback %llu, "
                "per position [",
                label, r.generated_token_ids.size(), static_cast<unsigned long long>(s.rounds),
                static_cast<unsigned long long>(s.drafted_tokens),
                static_cast<unsigned long long>(s.accepted_tokens),
                static_cast<unsigned long long>(s.fallback_steps));
    for (std::size_t i = 0; i < s.accepted_per_position.size(); ++i) {
        std::printf("%s%llu", i ? " " : "",
                    static_cast<unsigned long long>(s.accepted_per_position[i]));
    }
    std::printf("]\n");
}

void exactness(const char* artifact) {
    const std::vector<ninfer::TokenId> ids  = prompt(0, 33);
    const auto mtp                          = generate_once(artifact, ids);
    const ninfer::GenerationResult no_draft = generate_once(artifact, ids, true);
    const std::string oracle_path           = scratch_path("ninfer_m5_mtp_oracle_") + ".txt";
    {
        std::ofstream out(oracle_path);
        for (const auto id : ids) { out << id << ' '; }
        for (const auto id : no_draft.generated_token_ids) { out << id << ' '; }
        out << '\n';
    }
    const ninfer::GenerationResult oracle = generate_once(artifact, ids, false, oracle_path);
    std::remove(oracle_path.c_str());
    std::printf("exactness, tp %d:\n", g_tp);
    print("MTP", mtp);
    print("no drafts", no_draft);
    print("oracle drafts", oracle);
    check(no_draft.generated_token_ids.size() == kOutput, "exactness: full budget");
    check(no_draft.speculative.drafted_tokens == 0, "exactness: the control drafts nothing");
    check(mtp.generated_token_ids == no_draft.generated_token_ids,
          "exactness: MTP tokens equal the no-draft tokens");
    check(oracle.generated_token_ids == no_draft.generated_token_ids,
          "exactness: oracle-draft tokens equal the no-draft tokens");
    check(oracle.speculative.drafted_tokens > 0 &&
              oracle.speculative.accepted_tokens == oracle.speculative.drafted_tokens,
          "exactness: every oracle draft is accepted");
    check(oracle.speculative.fallback_steps >= 1,
          "exactness: the last round (one token of budget) has extent 0");
}

// Counts the streamed output deltas of one request.
struct CountingSink final : ninfer::OutputSink {
    std::atomic<int> deltas{0};

    void start(ninfer::GenerationStart) override {}

    void progress(ninfer::PromptProgress) override {}

    void timing(ninfer::GenerationTimingObservation) override {}

    void publish(ninfer::OutputDelta) override { ++deltas; }
};

void cancelled_row(const char* artifact) {
    const std::vector<ninfer::TokenId> long_prompt  = prompt(0, 33);
    const std::vector<ninfer::TokenId> short_prompt = prompt(20, 17);
    const std::vector<ninfer::TokenId> later_prompt = prompt(40, 21);
    ninfer::GenerationResult survivor, cancelled, later;
    {
        ninfer::Engine engine(options(artifact, 2, false));
        ninfer::GenerationHandle a =
            engine.submit(engine.prepare_tokens(long_prompt, false), greedy(200),
                          ninfer::OutputConsumerMode::Streaming);
        ninfer::GenerationHandle b =
            engine.submit(engine.prepare_tokens(short_prompt, false), greedy(64));
        CountingSink sink;
        cancelled = a.wait(&sink, ninfer::CancellationView([&] { return sink.deltas >= 6; }));
        survivor  = b.wait();
        later     = generate(engine, later_prompt, kOutput);
    }
    ninfer::GenerationResult fresh;
    {
        ninfer::Engine engine(options(artifact, 2, false));
        fresh = generate(engine, later_prompt, kOutput);
    }
    std::printf("cancelled row, tp %d:\n", g_tp);
    print("cancelled", cancelled);
    print("survivor", survivor);
    print("later request", later);
    print("same request, fresh engine", fresh);
    check(cancelled.finish_reason == ninfer::FinishReason::Cancelled &&
              cancelled.generated_token_ids.size() >= 6 &&
              cancelled.generated_token_ids.size() < 200,
          "cancelled row: the request is cancelled mid-decode");
    check(survivor.generated_token_ids.size() == 64,
          "cancelled row: the survivor finishes its budget");
    check(later.generated_token_ids == fresh.generated_token_ids,
          "cancelled row: a later request equals the same request on a fresh engine");
}

void continuation(const char* artifact) {
    const std::vector<ninfer::TokenId> first_prompt = prompt(0, 33);
    const auto run                                  = [&](bool drafts, bool extend) {
        ninfer::EngineOptions o    = options(artifact, 1, true);
        o.validation.mtp_no_drafts = !drafts;
        ninfer::Engine engine(o);
        const auto first = engine.generate(engine.prepare_tokens(first_prompt), greedy(24, true));
        std::vector<ninfer::TokenId> second = first_prompt;
        second.insert(second.end(), first.generated_token_ids.begin(),
                                                       first.generated_token_ids.end());
        if (extend) {
            const std::vector<ninfer::TokenId> more = prompt(40, 17);
            second.insert(second.end(), more.begin(), more.end());
        }
        return engine.generate(engine.prepare_tokens(second), greedy(kOutput, true));
    };
    std::printf("continuation through the MTP bridge, tp %d:\n", g_tp);
    const ninfer::GenerationResult exact          = run(true, false);
    const ninfer::GenerationResult exact_no_draft = run(false, false);
    print("exact continuation: MTP", exact);
    print("exact continuation: no drafts", exact_no_draft);
    check(exact.prefix_reuse_path == ninfer::PrefixReusePath::PrivateEndpoint,
          "continuation: the exact repeat resumes the first turn's endpoint");
    check(exact.generated_token_ids == exact_no_draft.generated_token_ids,
          "continuation: exact repeat, MTP tokens equal the no-draft tokens");
    const ninfer::GenerationResult mtp      = run(true, true);
    const ninfer::GenerationResult no_draft = run(false, true);
    print("continuation: MTP", mtp);
    print("continuation: no drafts", no_draft);
    std::printf("  continuation: reused %u of %u prompt tokens (path %d)\n",
                mtp.reused_prompt_tokens, mtp.prompt.prompt_tokens,
                static_cast<int>(mtp.prefix_reuse_path));
    check(mtp.prefix_reuse_path == ninfer::PrefixReusePath::PrivateEndpoint &&
              mtp.reused_prompt_tokens > first_prompt.size(),
          "continuation: the second turn resumes the first turn's endpoint");
    check(mtp.speculative.drafted_tokens > 0, "continuation: the second turn runs MTP rounds");
    check(mtp.generated_token_ids == no_draft.generated_token_ids,
          "continuation: resumed MTP tokens equal the resumed no-draft tokens");
}

// The chat format is the family's code: a template file would have no effect, so it stops the
// start.
void chat_template_refused(const char* artifact) {
    ninfer::EngineOptions o = options(artifact, 1, false);
    o.chat_template_path    = "template.jinja";
    std::string message;
    try {
        ninfer::Engine engine(o);
    } catch (const std::invalid_argument& error) { message = error.what(); }
    check(message.find("--chat-template") != std::string::npos,
          "a chat template file is refused at startup");
}

void lookup_windows(const char* artifact) {
    constexpr std::uint32_t kContext = 1024, kTokens = 200;
    std::vector<ninfer::TokenId> ids = prompt(0, 1);
    for (int copy = 0; copy < 6; ++copy) {
        const std::vector<ninfer::TokenId> line = prompt(1, 40);
        ids.insert(ids.end(), line.begin(), line.end());
    }
    const auto run = [&](bool lookup) {
        ninfer::EngineOptions o     = options(artifact, 1, false);
        o.max_context               = kContext;
        o.kv_capacity               = ninfer::KvCapacityPolicy::explicit_capacity(kContext);
        o.validation                = {};
        o.speculative.prompt_lookup = lookup;
        ninfer::Engine engine(o);
        ninfer::GenerationObservationOptions observation;
        observation.accepted_length_steps = kTokens;
        return engine
            .submit(engine.prepare_tokens(ids, false), greedy(kTokens),
                    ninfer::OutputConsumerMode::Aggregate, observation)
            .wait();
    };
    std::printf("prompt lookup, tp %d:\n", g_tp);
    const ninfer::GenerationResult mtp = run(false);
    print("MTP", mtp);
    std::size_t repeated = 0;
    while (repeated < mtp.generated_token_ids.size() &&
           mtp.generated_token_ids[repeated] == kIds[1 + repeated % 40]) {
        ++repeated;
    }
    if (repeated != kTokens) {
        std::printf("  skipped: this model does not go on with the text (%zu tokens of it)\n",
                    repeated);
        return;
    }
    const ninfer::GenerationResult lookup = run(true);
    print("lookup", lookup);
    int kept = 0;
    for (const std::uint8_t n : lookup.speculative.accepted_lengths) {
        if (n != ninfer::kSpeculativeFallbackStep) { kept = std::max(kept, static_cast<int>(n)); }
    }
    check(kept > 15, "prompt lookup: a window of 32 columns keeps its drafts (" +
                         std::to_string(kept) + " in one round)");
    check(lookup.generated_token_ids == mtp.generated_token_ids,
          "prompt lookup: the tokens equal the MTP run's");
}

void sampled_tokens(const char* artifact) {
    const auto run = [&](bool every_logit) {
        const std::string log    = scratch_path("ninfer_m5_rounds_") + ".txt";
        ninfer::EngineOptions o  = options(artifact, 1, false);
        ninfer::RequestOptions r = greedy(2 * kOutput);
        if (every_logit) { o.validation.round_log = log; }
        r.execution.sampling.temperature = 1.0F;
        r.execution.sampling.seed        = 7;
        ninfer::GenerationResult result;
        {
            ninfer::Engine engine(o);
            result = engine.generate(engine.prepare_tokens(prompt(0, 33), false), r);
        }
        std::filesystem::remove(log);
        return result;
    };
    const ninfer::GenerationResult screened = run(false), whole = run(true);
    std::printf("sampling, tp %d:\n", g_tp);
    print("screened head", screened);
    print("whole head", whole);
    check(screened.generated_token_ids.size() == 2 * kOutput, "sampling: full budget");
    check(screened.generated_token_ids == whole.generated_token_ids,
          "sampling: the screened head's tokens equal the whole head's");
}

void device_layers(const char* artifact) {
    constexpr std::uint64_t kLayerBytes = 512ULL * 3'342'336ULL; // one expert layer's banks
    ninfer::LoadSummary loaded;
    const auto run = [&](ninfer::RoutedExpertBackend backend, std::uint32_t layers, bool drafts) {
        ninfer::EngineOptions o            = options(artifact, 1, false);
        o.validation.mtp_no_drafts         = !drafts;
        o.routed_experts.backend           = backend;
        o.routed_experts.exclusive_layers  = layers;
        o.routed_experts.stream_min_tokens = 0; // the ring needs more layers than these models have
        ninfer::Engine engine(o);
        loaded = engine.load_summary();
        return generate(engine, prompt(0, 33), kOutput);
    };
    using enum ninfer::RoutedExpertBackend;
    std::printf("experts on the GPUs alone, tp %d:\n", g_tp);
    const ninfer::GenerationResult first = run(Offload, 1, true);
    print("first layer: MTP", first);
    // The banks of the Text layers and of the MTP layer. The resident backend holds them whole:
    // the oracle of the small models only.
    const std::uint64_t layers =
        (loaded.host_mapped_bytes + loaded.host_released_bytes) / kLayerBytes;
    if (g_kv_ram || layers < 2 || layers > 4) {
        const ninfer::GenerationResult no_draft = run(Offload, 1, false);
        print("first layer: no drafts", no_draft);
        check(first.generated_token_ids == no_draft.generated_token_ids,
              "device layers: MTP tokens equal the no-draft tokens");
        return;
    }
    const auto text                         = static_cast<std::uint32_t>(layers - 1);
    const ninfer::GenerationResult mtp      = run(Offload, text, true);
    const std::uint64_t mapped              = loaded.host_mapped_bytes;
    const std::uint64_t released            = loaded.host_released_bytes;
    const ninfer::GenerationResult resident = run(Resident, 0, false);
    print("resident: no drafts", resident);
    print("device layers: MTP", mtp);
    check(mtp.generated_token_ids == resident.generated_token_ids,
          "device layers: MTP tokens equal the resident backend's no-draft tokens");
    check(released / kLayerBytes == text && mapped / kLayerBytes == 1,
          "device layers: the RAM keeps the MTP layer's bank alone (" + std::to_string(mapped) +
              " bytes, " + std::to_string(released) + " released)");
}

void prompt_copies(const char* artifact) {
    if (g_tp != 2) { return; }
    int forward = 0, reverse = 0;
    if (cudaDeviceCanAccessPeer(&forward, 0, 1) != cudaSuccess ||
        cudaDeviceCanAccessPeer(&reverse, 1, 0) != cudaSuccess) {
        throw std::runtime_error("cudaDeviceCanAccessPeer failed");
    }
    if (!g_kv_ram && forward != 0 && reverse != 0) { return; } // the direct copies are the point
    check(::dlsym(RTLD_DEFAULT, "cudaMemcpyPeerAsync") ==
              reinterpret_cast<void*>(&cudaMemcpyPeerAsync),
          "prompt copies: the engine calls this file's cudaMemcpyPeerAsync");
    ninfer::Engine engine(options(artifact, 1, false));
    g_direct_copies   = 0;
    const auto result = generate(engine, prompt(0, 33), 1);
    const int copies  = g_direct_copies;
    check(result.generated_token_ids.size() == 1 && copies == 0,
          "prompt copies: none goes from GPU to GPU directly (" + std::to_string(copies) + ")");
}

} // namespace

// The engine's eager copies from one GPU to the other all end in this entry point of the CUDA
// runtime (ninfer::memcpy_device_async). The executable's definition comes first: it counts them.
extern "C" cudaError_t cudaMemcpyPeerAsync(void* destination, int destination_device,
                                           const void* source, int source_device, std::size_t count,
                                           cudaStream_t stream) {
    using Copy = cudaError_t (*)(void*, int, const void*, int, std::size_t, cudaStream_t);
    static const auto copy = reinterpret_cast<Copy>(::dlsym(RTLD_NEXT, "cudaMemcpyPeerAsync"));
    ++g_direct_copies;
    return copy(destination, destination_device, source, source_device, count, stream);
}

int main(int argc, char** argv) {
    const char* artifact = std::getenv("NINFER_TEST_M5_ARTIFACT");
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string_view option = argv[i];
        if (option == "--artifact") {
            artifact = argv[i + 1];
        } else if (option == "--tp") {
            g_tp = std::atoi(argv[i + 1]);
        } else if (option == "--kv-ram") {
            g_kv_ram = std::atoi(argv[i + 1]) != 0;
        }
    }
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "skip: no --artifact and NINFER_TEST_M5_ARTIFACT is not set\n";
        return 77;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < g_tp) {
        std::cout << "skip: tp " << g_tp << " needs " << g_tp << " CUDA device(s)\n";
        return 77;
    }
    try {
        chat_template_refused(artifact);
        prompt_copies(artifact);
        exactness(artifact);
        cancelled_row(artifact);
        continuation(artifact);
        lookup_windows(artifact);
        sampled_tokens(artifact);
        device_layers(artifact);
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
    std::printf("%s: %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
