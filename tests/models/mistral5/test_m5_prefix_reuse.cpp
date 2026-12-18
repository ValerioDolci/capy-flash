// Prefix reuse of the Mistral 5 Program through the public Engine (NINFER_TEST_M5_ARTIFACT or
// --artifact; skips (77) without it or with fewer CUDA devices than --tp).
//
// The criterion is identity: a request that resumes a retained prefix generates what the same
// request generates from the root.
//   (i)   endpoint: request 2 = request 1's prompt + its generation + a tail resumes request 1's
//         private endpoint (every executed token but the last). Its cold run computes the decoded
//         span as a prompt chunk, through other kernels than decode, so the tokens are required
//         equal only with --prefill-chunk 1 (or --strict 1) and reported otherwise.
//   (ii)  shared prefix: chat request B shares request A's system message, marked as a shared
//         stable prefix; B resumes the capture at the end of it. B alone on a fresh Engine splits
//         its prefill at the same frontier, so its state is computed identically: equal tokens.
//         Skipped with --chat 0 (a frontend without the chat template).
//   (iii) no common prefix: an unrelated request starts from the root and equals its cold run.
//   (iv)  disk tier (--disk 1): an Engine with a disk directory runs a 4,160-token request and
//         saves its conversation at shutdown (Engine::persist_context_cache); a new Engine on the
//         same directory resumes the second turn from the disk and generates what the same turn
//         resumed in VRAM generated.
// With --spec K the Engine decodes by MTP rounds (K drafts): resumes go through the MTP bridge.
// With --kv-ram 1 the K/V live in RAM (EngineOptions::kv_ram_active).
//
// Usage: ninfer_mistral5_prefix_reuse_test [--artifact ART] [--tp 1|2] [--prefill-chunk N]
//        [--spec K] [--chat 0|1] [--strict 0|1] [--kv-ram 0|1] [--disk 0|1]
#include "ninfer/engine.h"

#include <cuda_runtime.h>

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace ninfer;

// The first 64 ids of the reference's synth320 prompt (tekken, BOS first).
const std::vector<TokenId> kIds = {
    1,     3969,   167552, 1507,  25820,  1656,  37764,  75153,  2265,  9285,  108959,
    1440,  144201, 4435,   91639, 124207, 32273, 1897,   1044,   17130, 13281, 194379,
    21734, 1440,   16453,  7511,  192075, 12750, 3573,   194139, 6248,  55613, 1506,
    21137, 211573, 1046,   1879,  15327,  47938, 142486, 148678, 2584,  1327,  58479,
    17234, 4770,   1327,   20940, 52419,  59422, 6755,   68314,  1452,  2884,  17973,
    4444,  3620,   1284,   1919,  1309,   1784,  1309,   1453,   1032,
};
constexpr std::uint32_t kOutput = 48;

int failures     = 0;
bool strict_bits = true;

void check(bool condition, const std::string& what) {
    std::printf("%s %s\n", condition ? "ok  " : "FAIL", what.c_str());
    if (!condition) { ++failures; }
}

void same_tokens(const std::vector<TokenId>& a, const std::vector<TokenId>& b,
                 const std::string& what, bool strict) {
    if (strict) {
        check(a == b, what);
        return;
    }
    std::size_t first = 0;
    while (first < a.size() && first < b.size() && a[first] == b[first]) { ++first; }
    std::printf("info %s: %s (first difference at %zu of %zu/%zu)\n", what.c_str(),
                a == b ? "identical" : "different", first, a.size(), b.size());
}

std::vector<TokenId> slice(std::size_t begin, std::size_t count) {
    return {kIds.begin() + static_cast<std::ptrdiff_t>(begin),
            kIds.begin() + static_cast<std::ptrdiff_t>(begin + count)};
}

std::vector<TokenId> join(std::vector<TokenId> a, const std::vector<TokenId>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

RequestOptions greedy(bool allow_reuse) {
    RequestOptions options;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.requested_output_tokens = kOutput;
    options.execution.allow_prefix_reuse      = allow_reuse;
    options.stop.include_model_defaults       = false;
    options.output.raw                        = true;
    return options;
}

struct Turn {
    std::vector<TokenId> generated;
    std::uint32_t reused = 0;
    PrefixReusePath path = PrefixReusePath::Root;
};

Turn report(GenerationResult result, std::size_t prompt_tokens, const char* label) {
    Turn out{.generated = std::move(result.generated_token_ids),
             .reused    = result.reused_prompt_tokens,
             .path      = result.prefix_reuse_path};
    std::printf("%-12s prompt %5zu | reused %5u | path %d | generated %zu | drafted %llu "
                "accepted %llu\n",
                label, prompt_tokens, out.reused, static_cast<int>(out.path), out.generated.size(),
                static_cast<unsigned long long>(result.speculative.drafted_tokens),
                static_cast<unsigned long long>(result.speculative.accepted_tokens));
    return out;
}

Turn run(Engine& engine, const std::vector<TokenId>& prompt, bool allow_reuse, const char* label) {
    return report(engine.generate(engine.prepare_tokens(prompt), greedy(allow_reuse)),
                  prompt.size(), label);
}

// A chat prompt: a shared system message and one question, with an explicit shared-prefix
// boundary after the system message.
PromptInput chat_prompt(const std::string& question) {
    const auto message = [](ChatRole role, std::string text) {
        ChatMessage m;
        m.role = role;
        m.parts.push_back(
            MessagePart{.kind = MessagePartKind::Text, .text = std::move(text), .media = {}});
        return m;
    };
    PromptInput input;
    input.messages.push_back(message(
        ChatRole::System,
        "You are the warehouse assistant of the Verona depot. Every morning the depot receives "
        "crates of apples, pears and plums from the farms of the Adige valley; each crate is "
        "logged with its farm, its weight and the day of arrival. Answer questions about the "
        "log briefly and precisely, and say so when the log does not contain the answer."));
    input.messages.push_back(message(ChatRole::User, question));
    input.options.enable_thinking = false;
    input.context_cache.markers.push_back(PromptCacheMarker{
        .after_message_count = 1,
        .kind                = PromptCacheMarkerKind::SharedStablePrefix,
        .evidence            = SharedCandidateEvidence::ExplicitBoundary,
        .location            = PromptCacheMarkerLocation::MessageBoundary,
    });
    input.context_cache.allow_engine_automatic_shared_prefixes = false;
    return input;
}

Turn run_chat(Engine& engine, const PromptInput& input, const char* label) {
    PreparedPrompt prepared  = engine.prepare(input);
    const std::size_t tokens = prepared.summary().prompt_tokens;
    return report(engine.generate(std::move(prepared), greedy(true)), tokens, label);
}

} // namespace

int main(int argc, char** argv) {
    const char* env             = std::getenv("NINFER_TEST_M5_ARTIFACT");
    std::string artifact        = env != nullptr ? env : "";
    int tp                      = 1;
    std::uint32_t prefill_chunk = 128;
    std::uint32_t draft_tokens  = 0;
    bool chat                   = true;
    int strict                  = -1;
    bool kv_ram                 = false;
    bool disk                   = false;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string_view option = argv[i];
        if (option == "--artifact") {
            artifact = argv[i + 1];
        } else if (option == "--tp") {
            tp = std::atoi(argv[i + 1]);
        } else if (option == "--prefill-chunk") {
            prefill_chunk = static_cast<std::uint32_t>(std::atoi(argv[i + 1]));
        } else if (option == "--spec") {
            draft_tokens = static_cast<std::uint32_t>(std::atoi(argv[i + 1]));
        } else if (option == "--chat") {
            chat = std::atoi(argv[i + 1]) != 0;
        } else if (option == "--strict") {
            strict = std::atoi(argv[i + 1]);
        } else if (option == "--kv-ram") {
            kv_ram = std::atoi(argv[i + 1]) != 0;
        } else if (option == "--disk") {
            disk = std::atoi(argv[i + 1]) != 0;
        }
    }
    if (artifact.empty()) {
        std::printf("skip: no --artifact and NINFER_TEST_M5_ARTIFACT is not set\n");
        return 77;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < tp) {
        std::printf("skip: tp %d needs %d CUDA device(s)\n", tp, tp);
        return 77;
    }
    EngineOptions options;
    options.artifact_path         = artifact;
    options.tp                    = tp;
    options.devices               = tp == 2 ? std::vector<int>{0, 1} : std::vector<int>{0};
    options.kv_cache              = KvCacheStorage::BFloat16;
    options.max_context           = 1024;
    options.kv_capacity           = KvCapacityPolicy::explicit_capacity(1024);
    options.max_concurrency       = 1;
    options.prefill_chunk         = prefill_chunk;
    options.context_cache.enabled = true;
    if (tp == 2) { // as ninfer-serve at tp 2: no Host tier on rank 1
        options.context_cache.host_state_slots       = 0;
        options.context_cache.host_kv_capacity_bytes = 0;
    }
    options.kv_ram_active = kv_ram;
    // The offload backend's residency fixed at initialization: a reused prefix and its cold run
    // then run every expert on the same side (GPU or CPU), whose sums differ in order.
    options.validation.enabled       = true;
    options.validation.expert_freeze = ExpertResidencyFreeze::FreezeAll;
    if (draft_tokens > 0) {
        options.speculative.backend      = SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = draft_tokens;
    }
    strict_bits = strict >= 0 ? strict != 0 : prefill_chunk == 1;
    try {
        Engine engine(options);
        const std::vector<TokenId> p1   = slice(0, 40);
        const std::vector<TokenId> tail = slice(48, 16);
        const std::vector<TokenId> p4   = join({1}, slice(24, 30));

        const Turn r1 = run(engine, p1, true, "r1 root");
        check(r1.path == PrefixReusePath::Root && r1.reused == 0, "r1 starts from the root");

        // (i) endpoint
        const std::vector<TokenId> r2_prompt = join(join(p1, r1.generated), tail);
        const Turn r2                        = run(engine, r2_prompt, true, "r2 resumed");
        const auto expect2 = static_cast<std::uint32_t>(p1.size() + r1.generated.size() - 1);
        check(r2.path == PrefixReusePath::PrivateEndpoint && r2.reused == expect2,
              "r2 resumes at r1's endpoint (" + std::to_string(expect2) + " tokens)");
        const Turn r2_cold = run(engine, r2_prompt, false, "r2 cold");
        check(r2_cold.path == PrefixReusePath::Root, "r2 cold starts from the root");
        same_tokens(r2.generated, r2_cold.generated,
                    "(i) endpoint resume generates the cold tokens", strict_bits);

        // (iii) no common prefix
        const Turn r4      = run(engine, p4, true, "r4 root");
        const Turn r4_cold = run(engine, p4, false, "r4 cold");
        check(r4.path == PrefixReusePath::Root, "(iii) unrelated prompt: root");
        same_tokens(r4.generated, r4_cold.generated, "(iii) root generates the cold tokens", true);

        // (iv) disk tier: saved at shutdown, resumed by a new Engine. The disk tier keeps
        // conversations of more than 4,096 tokens: a long prompt of the reference ids repeated.
        if (disk) {
            std::vector<TokenId> long_prompt = {kIds.front()};
            while (long_prompt.size() < 4160) {
                long_prompt.insert(long_prompt.end(), kIds.begin() + 1, kIds.end());
            }
            long_prompt.resize(4160);
            const char* scratch               = std::getenv("NINFER_TEST_SCRATCH_DIR");
            const std::filesystem::path where = scratch != nullptr && *scratch
                                                    ? std::filesystem::path(scratch)
                                                    : std::filesystem::temp_directory_path();
            const std::filesystem::path dir =
                where / ("ninfer_m5_disk_" + std::to_string(::getpid()));
            std::filesystem::remove_all(dir);
            std::filesystem::create_directories(dir);
            EngineOptions in_vram = options;
            in_vram.max_context   = 8192;
            in_vram.kv_capacity   = KvCapacityPolicy::explicit_capacity(8192);
            EngineOptions on_disk                     = in_vram;
            on_disk.context_cache.disk_directory      = dir;
            on_disk.context_cache.disk_capacity_bytes = 4ULL << 30;
            on_disk.context_cache.disk_min_free_bytes = 1ULL << 30;
            on_disk.context_cache.disk_idle_ms        = 0; // saved at shutdown only
            Turn v1, v2;
            std::vector<TokenId> second_prompt;
            {
                Engine vram(in_vram);
                v1            = run(vram, long_prompt, true, "v1 root");
                second_prompt = join(join(long_prompt, v1.generated), tail);
                v2            = run(vram, second_prompt, true, "v2 resumed");
            }
            {
                Engine first(on_disk);
                const Turn saved = run(first, long_prompt, true, "d1 root");
                check(saved.generated == v1.generated, "(iv) the disk Engine's first turn is v1's");
                first.persist_context_cache();
            }
            Turn resumed;
            {
                Engine second(on_disk);
                resumed = run(second, second_prompt, true, "d2 disk");
            }
            std::filesystem::remove_all(dir);
            check(resumed.reused > 4096 && resumed.reused == v2.reused,
                  "(iv) a new Engine resumes the second turn from the disk where the VRAM resume "
                  "did (" +
                      std::to_string(v2.reused) + " tokens)");
            same_tokens(resumed.generated, v2.generated,
                        "(iv) the disk resume generates the tokens of the VRAM resume", true);
        }

        // (ii) shared stable prefix of a chat system message
        if (chat) {
            const PromptInput a = chat_prompt("How many crates of pears arrived on the third day?");
            const PromptInput b = chat_prompt("Which farm sent the heaviest crate of plums?");
            const Turn ra       = run_chat(engine, a, "A");
            const Turn rb       = run_chat(engine, b, "B resumed");
            Turn fresh;
            {
                Engine other(options);
                fresh = run_chat(other, b, "B fresh");
            }
            (void)ra;
            check(rb.path == PrefixReusePath::SharedStablePrefix && rb.reused > 0,
                  "(ii) B resumes A's shared prefix");
            check(fresh.reused == 0, "(ii) the fresh Engine has nothing to resume");
            same_tokens(rb.generated, fresh.generated,
                        "(ii) resumed B generates the fresh Engine's tokens", true);
        }
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("%s: %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
