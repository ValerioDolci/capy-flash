// Long prompts of the Mistral 5 Program through the public Engine, whose wide prompt chunks run as
// passes (models/mistral5/execution/prompt_pass.h; Forward::run_pass).
// NINFER_TEST_M5_ARTIFACT or --artifact (with the mtp component); skips (77) without it or with
// fewer CUDA devices than --tp.
//
// Each scenario runs on three Engines and must generate the same tokens, with the same reuse of
// cached prefixes: chunks of up to --wide columns one by one, the same chunks as passes of 4 (2 at
// tp 2), and the chunks the backend chooses by itself.
//   root      a prompt of one pass.
//   endpoint  the next turn of that conversation, one more pass.
//   shared    two chats with one long system message: the first one's prefill is split at its end,
//             the second resumes there, and a fresh Engine generates the second one's tokens.
//   cancel    a prompt of several passes cancelled after its first prefill step; the same prompt
//             again from the root.
//   lanes     two long prompts submitted together.
//   rest      a prompt a little longer than a chunk: one prefill call, not two. Then the next turn
//             of that conversation, as many new tokens.
//
// A pass needs the slots of several expert layers beside the streaming ring: the released artifact
// has them, the synthetic one's two routed Text layers hold the ring alone and the test skips (77)
// after its first prompt. Where the slots lend less than --wide columns the chunks are that wide.
// --capacity is the KV pool in chunks of --wide.
//
// Usage: ninfer_mistral5_prompt_pass_engine_test [--artifact ART] [--tp 1|2] [--spec K]
//        [--chat 0|1] [--wide N] [--capacity N] [--exclusive-layers N]
#include "ninfer/engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>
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
constexpr std::uint32_t kOutput = 24;

std::uint32_t wide   = 4096; // the widest prompt chunk
std::uint32_t chunks = 4;    // of one pass
int failures         = 0;

void check(bool condition, const std::string& what) {
    std::printf("%s %s\n", condition ? "ok  " : "FAIL", what.c_str());
    if (!condition) { ++failures; }
}

// `count` ids: BOS, then the reference ids in an order that `seed` changes.
std::vector<TokenId> prompt(std::size_t count, std::size_t seed) {
    std::vector<TokenId> out = {kIds.front()};
    for (std::size_t i = 0; out.size() < count; ++i) {
        out.push_back(kIds[1 + (i * (seed + 1) + i / 63 * seed) % 63]);
    }
    return out;
}

RequestOptions greedy() {
    RequestOptions options;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.requested_output_tokens = kOutput;
    options.execution.allow_prefix_reuse      = true;
    options.stop.include_model_defaults       = false;
    options.output.raw                        = true;
    return options;
}

// Counts the prefill steps a request reports.
struct StepSink final : OutputSink {
    std::atomic<int> steps{0};
    std::uint32_t processed = 0;

    void start(GenerationStart) override {}

    void progress(PromptProgress progress) override {
        if (progress.processed_prompt_tokens > processed) {
            processed = progress.processed_prompt_tokens;
            ++steps;
        }
    }

    void timing(GenerationTimingObservation) override {}

    void publish(OutputDelta) override {}
};

struct Turn {
    std::vector<TokenId> generated;
    std::uint32_t reused = 0;
    PrefixReusePath path = PrefixReusePath::Root;
    FinishReason finish  = FinishReason::None;
    int steps            = 0;
};

Turn wait(GenerationHandle handle, const char* label, int cancel_after_steps = 0) {
    StepSink sink;
    GenerationResult result =
        handle.wait(&sink, cancel_after_steps > 0
                               ? CancellationView([&] { return sink.steps >= cancel_after_steps; })
                               : CancellationView{});
    Turn out{.generated = std::move(result.generated_token_ids),
             .reused    = result.reused_prompt_tokens,
             .path      = result.prefix_reuse_path,
             .finish    = result.finish_reason,
             .steps     = sink.steps};
    std::printf("  %-18s prompt %5u | reused %5u | path %d | steps %d | generated %zu\n", label,
                result.prompt.prompt_tokens, out.reused, static_cast<int>(out.path), out.steps,
                out.generated.size());
    return out;
}

GenerationHandle submit(Engine& engine, PreparedPrompt prepared) {
    return engine.submit(std::move(prepared), greedy(), OutputConsumerMode::Streaming,
                         GenerationObservationOptions{.prompt_progress = true});
}

Turn run(Engine& engine, const std::vector<TokenId>& ids, const char* label, int cancel = 0) {
    return wait(submit(engine, engine.prepare_tokens(ids)), label, cancel);
}

// The prefill calls (one expert window each) of a prompt.
std::uint64_t prefill_calls(Engine& engine, const std::vector<TokenId>& ids) {
    const std::uint64_t before            = engine.runtime_stats().expert_cache.windows;
    RequestOptions one                    = greedy();
    one.execution.requested_output_tokens = 1;
    (void)engine.submit(engine.prepare_tokens(ids), one).wait();
    return engine.runtime_stats().expert_cache.windows - before;
}

// The widest chunk the slots lend a workspace for, 0 where they hold no pass of several.
std::uint32_t lent_by_passes(const EngineOptions& options) {
    Engine engine(options);
    const std::uint64_t calls = prefill_calls(engine, prompt(4 * wide + 700, 0));
    const std::uint32_t lent  = engine.memory_summary().prefill_chunk;
    std::printf("a prompt of five chunks in %llu prefill calls, the slots lend %u columns\n",
                static_cast<unsigned long long>(calls), lent);
    return calls < 5 ? lent : 0;
}

// A long system message, marked as a shared stable prefix, and one question.
PromptInput chat_prompt(const std::string& question) {
    const auto message = [](ChatRole role, std::string text) {
        ChatMessage m;
        m.role = role;
        m.parts.push_back(
            MessagePart{.kind = MessagePartKind::Text, .text = std::move(text), .media = {}});
        return m;
    };
    std::string log = "You are the warehouse assistant of the depot. Its log:\n";
    for (int i = 0; i < 520; ++i) {
        log += "Crate " + std::to_string(1000 + 37 * i) + ": farm " + std::to_string(i % 17) +
               ", weight " + std::to_string(200 + i * 13 % 97) + " kg, day " +
               std::to_string(1 + i / 20) + ".\n";
    }
    PromptInput input;
    input.messages.push_back(message(ChatRole::System, std::move(log)));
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

// Every turn of the scenarios on one Engine.
struct Scenario {
    Turn root, endpoint, shared_a, shared_b, cancelled, again, lane_a, lane_b, rest, rest_turn;
    std::uint64_t rest_calls = 0;
};

Scenario run_scenario(const EngineOptions& options, bool chat) {
    std::printf("chunks of up to %u columns, %u a pass, tp %d:\n",
                options.routed_experts.prompt_chunk, options.routed_experts.prompt_pass_chunks,
                options.tp);
    Scenario out;
    Engine engine(options);
    const std::vector<TokenId> first = prompt((chunks - 1) * wide + 700, 0);
    out.root                         = run(engine, first, "root");
    std::vector<TokenId> second      = first;
    second.insert(second.end(), out.root.generated.begin(), out.root.generated.end());
    const std::vector<TokenId> more = prompt((chunks + 1) * wide / 2, 1);
    second.insert(second.end(), more.begin() + 1, more.end());
    out.endpoint = run(engine, second, "endpoint");
    if (chat) {
        out.shared_a = wait(
            submit(engine, engine.prepare(chat_prompt("Which farm sent the most?"))), "shared A");
        out.shared_b = wait(submit(engine, engine.prepare(chat_prompt("What came on day three?"))),
                            "shared B");
    }
    const std::vector<TokenId> other = prompt(5 * wide + 300, 2);
    out.cancelled                    = run(engine, other, "cancelled", 1);
    out.again                        = run(engine, other, "again");
    GenerationHandle a = submit(engine, engine.prepare_tokens(prompt(3 * wide + 90, 3)));
    GenerationHandle b = submit(engine, engine.prepare_tokens(prompt(2 * wide + 900, 4)));
    out.lane_a         = wait(std::move(a), "lane a");
    out.lane_b         = wait(std::move(b), "lane b");

    std::vector<TokenId> narrow = prompt(wide + 700, 5);
    out.rest                    = run(engine, narrow, "rest");
    narrow.insert(narrow.end(), out.rest.generated.begin(), out.rest.generated.end());
    const std::vector<TokenId> turn = prompt(wide + 700, 6);
    narrow.insert(narrow.end(), turn.begin() + 1, turn.end());
    out.rest_turn  = run(engine, narrow, "rest, next turn");
    out.rest_calls = prefill_calls(engine, prompt(wide + 700, 7));
    return out;
}

void same(const Turn& pass, const Turn& single, const std::string& what) {
    check(pass.generated == single.generated && !pass.generated.empty(), what + ": same tokens");
    check(pass.reused == single.reused && pass.path == single.path,
          what + ": same reused prefix (" + std::to_string(single.reused) + " tokens)");
}

} // namespace

int main(int argc, char** argv) {
    const char* env            = std::getenv("NINFER_TEST_M5_ARTIFACT");
    std::string artifact       = env != nullptr ? env : "";
    int tp                     = 1;
    std::uint32_t draft_tokens = 3;
    bool chat                  = true;
    std::uint32_t capacity     = 16;
    // Expert layers on the GPUs alone (RoutedExpertOptions::exclusive_layers).
    std::uint32_t exclusive_layers = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string_view option = argv[i];
        if (option == "--artifact") {
            artifact = argv[i + 1];
        } else if (option == "--tp") {
            tp = std::atoi(argv[i + 1]);
        } else if (option == "--spec") {
            draft_tokens = static_cast<std::uint32_t>(std::atoi(argv[i + 1]));
        } else if (option == "--chat") {
            chat = std::atoi(argv[i + 1]) != 0;
        } else if (option == "--wide") {
            wide = static_cast<std::uint32_t>(std::atoi(argv[i + 1]));
        } else if (option == "--capacity") {
            capacity = static_cast<std::uint32_t>(std::atoi(argv[i + 1]));
        } else if (option == "--exclusive-layers") {
            exclusive_layers = static_cast<std::uint32_t>(std::atoi(argv[i + 1]));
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
    options.artifact_path   = artifact;
    options.tp              = tp;
    options.devices         = tp == 2 ? std::vector<int>{0, 1} : std::vector<int>{0};
    options.max_context     = 8 * wide;
    options.kv_capacity     = KvCapacityPolicy::explicit_capacity(capacity * wide);
    options.max_concurrency = 2;
    options.prefill_chunk   = 1024;
    options.routed_experts.exclusive_layers = exclusive_layers;
    options.context_cache.enabled           = true;
    // The memory of serve-nemochonk-nano.sh.
    options.embedding_host                       = true;
    options.context_cache.host_kv_capacity_bytes = std::size_t{1} << 30;
    if (tp == 2) { // as ninfer-serve at tp 2: no Host tier on rank 1
        options.context_cache.host_state_slots       = 0;
        options.context_cache.host_kv_capacity_bytes = 0;
    }
    // The offload backend's residency fixed at initialization: an expert's value depends on
    // whether the GPU or the CPU runs it (order of the FP32 sums).
    options.validation.enabled       = true;
    options.validation.expert_freeze = ExpertResidencyFreeze::FreezeAll;
    if (draft_tokens > 0) {
        options.speculative.backend      = SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = draft_tokens;
    }
    if (tp == 2) { chunks = 2; }
    try {
        const EngineOptions chosen                = options;
        options.routed_experts.prompt_chunk       = wide;
        options.routed_experts.prompt_pass_chunks = chunks;
        const std::uint32_t lent                  = lent_by_passes(options);
        if (lent == 0) {
            std::printf("skip: the artifact's expert layers cannot lend a pass its workspace\n");
            return 77;
        }
        wide                                = std::min(wide, lent);
        options.routed_experts.prompt_chunk = wide;
        EngineOptions single                = options;

        single.routed_experts.prompt_pass_chunks = 1;
        const Scenario one                       = run_scenario(single, chat);
        check(one.rest_calls == 2, "chunk by chunk: two prefill calls for the prompt with a rest");
        check(one.endpoint.path == PrefixReusePath::PrivateEndpoint, "endpoint: resumed");
        check(one.rest_turn.path == PrefixReusePath::PrivateEndpoint, "rest, next turn: resumed");
        check(!chat || (one.shared_b.path == PrefixReusePath::SharedStablePrefix &&
                        one.shared_b.reused > 8192),
              "shared B: resumed after the system message");
        for (const EngineOptions& several : {options, chosen}) {
            const Scenario pass = run_scenario(several, chat);
            same(pass.root, one.root, "root");
            same(pass.endpoint, one.endpoint, "endpoint");
            if (chat) {
                same(pass.shared_a, one.shared_a, "shared A");
                same(pass.shared_b, one.shared_b, "shared B");
                Engine fresh(several);
                const Turn alone =
                    wait(submit(fresh, fresh.prepare(chat_prompt("What came on day three?"))),
                         "B fresh");
                check(alone.reused == 0 && alone.generated == pass.shared_b.generated,
                      "shared B: the fresh Engine generates the same tokens");
            }
            // The cancellation may land on the first token: the prompt has two or three steps.
            check(pass.cancelled.finish == FinishReason::Cancelled &&
                      pass.cancelled.generated.size() <= 1,
                  "cancel: cancelled after a prefill step");
            check(pass.again.generated == one.again.generated && !pass.again.generated.empty(),
                  "cancel: the prompt again generates the same tokens");
            same(pass.lane_a, one.lane_a, "lane a");
            same(pass.lane_b, one.lane_b, "lane b");
            same(pass.rest, one.rest, "rest");
            same(pass.rest_turn, one.rest_turn, "rest, next turn");
            check(pass.rest_calls == 1, "rest: one prefill call");
        }
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("%s: %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
