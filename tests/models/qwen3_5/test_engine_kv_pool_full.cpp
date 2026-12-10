// A request whose Main KV pages are taken between its admission and its reservation while other
// requests run is queued again and completes, at most twice; with nothing running, or the third
// time, it fails alone with kv_cache_full. A prompt capture whose pages are taken is skipped. The
// Engine keeps serving and the retained context stays usable. Needs NINFER_TEST_QWEN4_ARTIFACT
// (the synthetic Flash-Next artifact of tools/capy_flash/make_test_artifact.sh, one board); skips
// (77) otherwise.
//
// Admission prices a request against the pages free at that moment. Its materialization then
// spans scheduler boundaries while its copies run (pressure moving retained KV to the Host, Host
// restores, a partial-tail copy), and the decode rounds in between extend the Device KV leases of
// the running requests from the same pool: with eight agent requests on a pool sized for one
// 256K context, those leases took the pages a prefix fork had been admitted with, its reservation
// threw std::bad_alloc and the Engine failed every active and queued request. A prompt capture
// (an active capture transaction) has the same race: planned at a prefill boundary, it reserves
// its KV snapshot only after its own pressure copies. Here link-time wrappers play those running
// requests, so the collision happens at a chosen point: around DeviceKVPagePool::
// resize_reservation, armed, the next reservation that starts from no pages (an activation, a
// prefix fork) finds every free page of the pool held by a reservation of the wrapper for its
// duration; around Program::progress_context_transaction, the capture's transaction finds them
// held for the whole step. They come back right after. The production path has no fault hooks.
// Real requests decode meanwhile ("runners"): the Engine queues a request again only while some
// request runs, since without one the shortage cannot come from a running lease.
//
// Variants (NINFER_TEST_KV_FULL=<name> runs one; unset, all, each on its own
// Engine):
//   activation  a conversation that shares nothing with the retained one (Root: the activation
//               reserves the pages);
//   fork        a branch of a retained conversation (Retain: the prefix fork reserves them).
//   consume     the next turn of the retained conversation (ConsumeToActive: the source is
//               truncated to its turn closure, then the activation reserves them).
//   backend     a Root activation with MTP: the Main KV activation succeeds, the Backend KV one
//               finds its pool full.
//   restore     the place a running Engine failed: a Host KV tier, the retained conversation
//               moved to it by the pressure of a long request, then a branch of it, whose prefix
//               fork reserves its pages only after the Host restores (one boundary later).
//   capture     the shared-prefix capture at the tool boundary of a new conversation (its KV
//               snapshot needs a page for the non-aligned tail).
//   alone       an activation that collides while nothing runs: it fails with kv_cache_full at
//               once, without being queued again.
//   limit       an activation that collides at every attempt while three runners finish one
//               after the other: queued again twice, then kv_cache_full.
//   stream      a streaming request with prompt progress, a branch of a conversation whose first
//               turn is still running, is admitted from Root, collides, and is admitted again as
//               a fork of the turn once it finished: the two admissions reuse different prompts.
//               Its stream must start once, with the reuse of the admission that ran, and its
//               progress must agree with that start (what the protocol encoders require).
// activation, fork, consume and backend collide eight times in a row (more collisions than lanes
// and state slots), each time while a runner decodes, every second request consumed as a stream
// with prompt progress: each time the request is queued again (the Engine counts it), waits for
// the runner to leave and completes its answer by the same path (Root, or a fork of the retained
// conversation), a stream starting once with the reuse of the admission that ran; afterwards the
// Engine holds what an Engine that served the same requests without collisions holds (lanes, Main
// and Backend KV pages and leases, Device and Host StateImages, Host KV: a single lost unit
// shows), the answers have the same tokens, and the retained conversation continues from its
// context. restore collides once, after its Host restores, and is queued again. capture must
// complete its answer with the capture skipped (aborted), with the same tokens as the same request
// on an Engine where the capture succeeds, holding afterwards what an Engine without shared
// prefixes holds (the conversation's own continuation), and must serve the next turn. That Engine
// is the reference because it runs the same plan: the capture frontier also ends a prefill chunk,
// so an Engine without shared prefixes splits the prompt differently, which may change the bits by
// itself (it does on the synthetic artifact).
#include "ninfer/engine.h"
#include "core/paged_kv_cache.h"
#include "single_device_fit.h"
#include "models/load_options.h"
#include "models/qwen3_5/program/program.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

std::atomic<bool> g_armed{false};
// Armed: reservations from no pages that pass before the one that finds the pool full, and the
// further collisions after it (it stays armed for them).
std::atomic<int> g_skip{0};
std::atomic<int> g_again{0};
std::atomic<int> g_taken{0};
// capture variant: 1 = armed, waiting for the request's own activation; 2 = the next context
// transaction step (the capture's) finds the Main KV pool full; 3 = done.
std::atomic<int> g_capture_stage{0};
std::atomic<ninfer::DeviceKVPagePool*> g_main_pool{nullptr};

} // namespace

extern "C" {
// void ninfer::DeviceKVPagePool::resize_reservation(DeviceKVPageReservation&, unsigned int)
void __real__ZN6ninfer16DeviceKVPagePool18resize_reservationERNS_23DeviceKVPageReservationEj(
    ninfer::DeviceKVPagePool* self, ninfer::DeviceKVPageReservation& reservation,
    std::uint32_t pages);

void __wrap__ZN6ninfer16DeviceKVPagePool18resize_reservationERNS_23DeviceKVPageReservationEj(
    ninfer::DeviceKVPagePool* self, ninfer::DeviceKVPageReservation& reservation,
    std::uint32_t pages) {
    int activation = 1;
    if (pages != 0 && reservation.pages() == 0 &&
        g_capture_stage.compare_exchange_strong(activation, 2)) {
        g_main_pool.store(self);
    }
    if (pages == 0 || reservation.pages() != 0 || !g_armed.load() || g_skip.fetch_sub(1) > 0) {
        __real__ZN6ninfer16DeviceKVPagePool18resize_reservationERNS_23DeviceKVPageReservationEj(
            self, reservation, pages);
        return;
    }
    if (g_again.fetch_sub(1) <= 0) { g_armed.store(false); }
    // The running requests' leases hold every free page while this reservation is attempted.
    // Runs on the Engine worker, the only thread that reserves pages.
    std::optional<ninfer::DeviceKVPageReservation> running = self->reserve(self->available_pages());
    g_taken.fetch_add(1);
    __real__ZN6ninfer16DeviceKVPagePool18resize_reservationERNS_23DeviceKVPageReservationEj(
        self, reservation, pages);
}

// ContextTransactionProgress ninfer::models::qwen3_5::Program::progress_context_transaction(
//     runtime::CancellationFlagView)
ninfer::models::qwen3_5::ContextTransactionProgress
__real__ZN6ninfer6models7qwen3_57Program28progress_context_transactionENS_7runtime20CancellationFlagViewE(
    ninfer::models::qwen3_5::Program* self, ninfer::runtime::CancellationFlagView cancellation);

ninfer::models::qwen3_5::ContextTransactionProgress
__wrap__ZN6ninfer6models7qwen3_57Program28progress_context_transactionENS_7runtime20CancellationFlagViewE(
    ninfer::models::qwen3_5::Program* self, ninfer::runtime::CancellationFlagView cancellation) {
    std::optional<ninfer::DeviceKVPageReservation> running;
    int capture = 2;
    if (g_capture_stage.compare_exchange_strong(capture, 3)) {
        ninfer::DeviceKVPagePool* pool = g_main_pool.load();
        running                        = pool->reserve(pool->available_pages());
        g_taken.fetch_add(1);
    }
    return __real__ZN6ninfer6models7qwen3_57Program28progress_context_transactionENS_7runtime20CancellationFlagViewE(
        self, cancellation);
}
}

namespace {

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

ninfer::EngineOptions engine_options(const char* artifact, std::uint32_t shared_prefixes = 0,
                                     bool mtp = false, bool host_tier = false) {
    ninfer::EngineOptions options;
    options.artifact_path                    = artifact;
    options.max_context                      = 4096;
    options.kv_capacity                      = ninfer::KvCapacityPolicy::explicit_capacity(4096);
    options.prefill_chunk                    = 1024;
    options.speculative.backend              = ninfer::SpeculativeBackend::None;
    options.max_concurrency                  = 2;
    options.max_pending_requests             = 2;
    options.context_cache.device_state_slots = 6;
    options.context_cache.host_state_slots   = 0;
    options.context_cache.host_kv_capacity_bytes            = 0;
    options.context_cache.max_private_continuations         = 4;
    options.context_cache.max_shared_prefixes               = shared_prefixes;
    options.context_cache.max_long_anchors_per_continuation = 0;
    if (mtp) {
        options.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 3;
    }
    if (host_tier) {
        options.context_cache.host_state_slots       = 4;
        options.context_cache.host_kv_capacity_bytes = 256ULL << 20;
    }
    return options;
}

std::string system_text(std::string_view role) {
    std::string text = "You are ";
    text += role;
    text += ". Call read_chunk once per turn.";
    for (std::uint32_t rule = 0; rule < 24; ++rule) {
        text += " Rule " + std::to_string(rule) + ": keep every chunk in its original order.";
    }
    return text;
}

std::string chunk(std::string_view tag, std::uint32_t lines) {
    std::string text;
    for (std::uint32_t line = 0; line < lines; ++line) {
        text += "chunk=";
        text += tag;
        text +=
            " line=" + std::to_string(line) + " key=value abcdefghijklmnopqrstuvwxyz0123456789\n";
    }
    return text;
}

// A tool loop: system, the task, then one read_chunk call and its result per entry of `results`.
ninfer::PromptInput tool_loop(const std::vector<std::string>& results, std::string session,
                              ninfer::CacheRetentionHint retention,
                              std::string_view role = "testing a tool loop",
                              bool shared_prefixes  = false) {
    ninfer::PromptInput prompt;
    ninfer::ChatMessage system;
    system.role = ninfer::ChatRole::System;
    system.parts.push_back(ninfer::MessagePart{
        .kind = ninfer::MessagePartKind::Text, .text = system_text(role), .media = {}});
    prompt.messages.push_back(std::move(system));
    ninfer::ChatMessage user;
    user.role = ninfer::ChatRole::User;
    user.parts.push_back(ninfer::MessagePart{.kind  = ninfer::MessagePartKind::Text,
                                             .text  = "Read the diagnostic chunks one at a time.",
                                             .media = {}});
    prompt.messages.push_back(std::move(user));
    for (std::size_t index = 0; index < results.size(); ++index) {
        const std::string call_id = "call_" + std::to_string(index + 1U);
        ninfer::ChatMessage assistant;
        assistant.role = ninfer::ChatRole::Assistant;
        assistant.tool_calls.push_back(ninfer::ToolCall{
            .id             = call_id,
            .name           = "read_chunk",
            .arguments_json = "{\"chunk\":" + std::to_string(index + 1U) + "}",
        });
        prompt.messages.push_back(std::move(assistant));
        ninfer::ChatMessage tool_result;
        tool_result.role         = ninfer::ChatRole::Tool;
        tool_result.tool_call_id = call_id;
        tool_result.parts.push_back(ninfer::MessagePart{
            .kind = ninfer::MessagePartKind::Text, .text = results[index], .media = {}});
        prompt.messages.push_back(std::move(tool_result));
    }
    prompt.options.enable_thinking   = true;
    prompt.options.preserve_thinking = false;
    prompt.options.tool_jsons        = {
        R"({"type":"function","function":{"name":"read_chunk","description":"Read one diagnostic chunk.","parameters":{"type":"object","properties":{"chunk":{"type":"integer"}},"required":["chunk"]}}})"};
    prompt.context_cache.session_key                            = std::move(session);
    prompt.context_cache.retention                              = retention;
    prompt.context_cache.allow_engine_automatic_shared_prefixes = shared_prefixes;
    return prompt;
}

ninfer::RequestOptions fixed_output(std::uint32_t tokens) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = tokens;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = true;
    options.stop.include_model_defaults       = false;
    return options;
}

// Returns once `count` requests decode and none waits or materializes.
bool wait_decoding(const ninfer::Engine& engine, std::uint32_t count) {
    for (int attempt = 0; attempt < 6000; ++attempt) {
        const ninfer::RuntimeStats stats = engine.runtime_stats();
        if (stats.decode_ready_requests >= count && stats.waiting_requests == 0 &&
            stats.materializing_requests == 0) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
}

// A short disposable request that decodes `tokens` tokens on its own thread: a running request
// whose lease the wrapper plays. finish() waits for its answer.
class Runner {
public:
    Runner(ninfer::Engine& engine, std::uint32_t tokens, std::string_view tag) {
        ninfer::PromptInput prompt;
        ninfer::ChatMessage user;
        user.role = ninfer::ChatRole::User;
        user.parts.push_back(ninfer::MessagePart{
            .kind  = ninfer::MessagePartKind::Text,
            .text  = "Runner " + std::string(tag) + ": count from one upwards, one number a line.",
            .media = {}});
        prompt.messages.push_back(std::move(user));
        prompt.context_cache.session_key = "kv-full-runner-" + std::string(tag);
        prompt.context_cache.retention   = ninfer::CacheRetentionHint::Disposable;
        handle_ = engine.submit(engine.prepare(std::move(prompt)), fixed_output(tokens));
        thread_ = std::thread([this] {
            try {
                tokens_ = handle_.wait().generated_token_ids.size();
            } catch (const std::exception& failure) { error_ = failure.what(); }
        });
    }

    Runner(const Runner&)            = delete;
    Runner& operator=(const Runner&) = delete;

    ~Runner() { (void)finish(); }

    // The runner's answer length, or nothing when it failed.
    std::optional<std::size_t> finish() {
        if (thread_.joinable()) { thread_.join(); }
        if (!error_.empty()) {
            std::cerr << "runner failed: " << error_ << '\n';
            return std::nullopt;
        }
        return tokens_;
    }

private:
    ninfer::GenerationHandle handle_;
    std::thread thread_;
    std::size_t tokens_ = 0;
    std::string error_;
};

// Long enough to still decode while the collided request is admitted and materialized.
constexpr std::uint32_t kRunnerTokens = 384;

// What an idle Engine holds: requests in each state, Main and Backend KV pages and leases, Device
// and Host StateImages, Host KV bytes.
struct Usage {
    std::uint32_t requests            = 0;
    std::uint32_t main_pages          = 0;
    std::uint32_t backend_pages       = 0;
    std::uint32_t main_lease_pages    = 0;
    std::uint32_t backend_lease_pages = 0;
    std::uint32_t device_states       = 0;
    std::uint32_t host_states         = 0;
    std::size_t host_kv_bytes         = 0;

    friend bool operator==(const Usage&, const Usage&) = default;
};

Usage usage_of(const ninfer::RuntimeStats& stats) {
    return Usage{
        .requests = stats.running_requests + stats.prefilling_requests +
                    stats.decode_ready_requests + stats.waiting_requests +
                    stats.materializing_requests + stats.capture_pending_requests +
                    stats.terminal_pending_requests,
        .main_pages          = stats.device_main_kv_occupied_pages,
        .backend_pages       = stats.device_backend_kv_occupied_pages,
        .main_lease_pages    = stats.device_main_kv_lease_pages,
        .backend_lease_pages = stats.device_backend_kv_lease_pages,
        .device_states       = stats.device_state_occupied_slots,
        .host_states         = stats.host_state_occupied_slots,
        .host_kv_bytes       = stats.host_kv_occupied_bytes,
    };
}

std::ostream& operator<<(std::ostream& out, const Usage& usage) {
    return out << "requests " << usage.requests << ", Main pages " << usage.main_pages << " (lease "
               << usage.main_lease_pages << "), Backend pages " << usage.backend_pages << " (lease "
               << usage.backend_lease_pages << "), StateImages " << usage.device_states << " + "
               << usage.host_states << " Host, Host KV " << usage.host_kv_bytes << " B";
}

// The Engine's usage once it is idle: the statistics are published at the worker's boundaries,
// so they are read until two reads a few milliseconds apart agree and no request is left.
Usage idle_usage(const ninfer::Engine& engine) {
    Usage previous = usage_of(engine.runtime_stats());
    for (int attempt = 0; attempt < 200; ++attempt) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const Usage current = usage_of(engine.runtime_stats());
        if (current == previous && current.requests == 0) { return current; }
        previous = current;
    }
    return previous;
}

// What a streaming consumer receives, checked as the protocol encoders check it: one start, then
// progress with the start's prompt and reuse, never going back.
class RecordingSink final : public ninfer::OutputSink {
public:
    void start(ninfer::GenerationStart start) override {
        ++starts;
        if (starts == 1) { first_start = start; }
    }

    void progress(ninfer::PromptProgress progress) override {
        ++progresses;
        if (!first_start || progress.total_prompt_tokens != first_start->prompt.prompt_tokens ||
            progress.reused_prompt_tokens != first_start->reused_prompt_tokens ||
            progress.processed_prompt_tokens < last_processed ||
            progress.processed_prompt_tokens < progress.reused_prompt_tokens) {
            ++inconsistent_progress;
        }
        last_processed = progress.processed_prompt_tokens;
    }

    void timing(ninfer::GenerationTimingObservation) override {}

    void publish(ninfer::OutputDelta) override {
        if (starts == 0) { ++deltas_before_start; }
    }

    int starts                   = 0;
    int progresses               = 0;
    int inconsistent_progress    = 0;
    int deltas_before_start      = 0;
    std::uint32_t last_processed = 0;
    std::optional<ninfer::GenerationStart> first_start;
};

// Sends the request `make()` builds `collisions` times, each time while a runner decodes, with the
// wrapper armed when `armed`: each time an armed request must be queued again (once), wait for the
// runner and complete its answer, and the Engine must stay available. Unarmed (the reference), the
// request is sent once the runner has finished, as the armed one completes. Every second request
// is consumed as a stream with prompt progress, whose start and progress must agree with the
// admission that ran. Returns the answers, or nothing when a check failed; `failures` counts the
// failed checks.
template <class Make>
std::optional<std::vector<ninfer::GenerationResult>>
send_collided(ninfer::Engine& engine, const std::string& label, Make&& make,
              std::uint32_t collisions, bool armed, int& failures, int skip = 0) {
    std::vector<ninfer::GenerationResult> answers;
    for (std::uint32_t collision = 0; collision < collisions; ++collision) {
        const int taken_before            = g_taken.load();
        const std::uint64_t queued_before = engine.runtime_stats().kv_cache_requeued_requests;
        // The same runner on both Engines: its retained answer counts in their usage.
        Runner runner(engine, kRunnerTokens, "collided");
        failures += check(wait_decoding(engine, 1), label + ": the runner did not start decoding");
        if (!armed) { failures += check(runner.finish().has_value(), label + ": runner failed"); }
        g_skip.store(skip);
        g_again.store(0);
        g_armed.store(armed);
        std::optional<ninfer::GenerationResult> result;
        std::string error;
        const bool stream = collision % 2U == 1U;
        RecordingSink sink;
        try {
            if (stream) {
                ninfer::GenerationObservationOptions observation;
                observation.prompt_progress = true;
                observation.live_timings    = true;
                ninfer::GenerationHandle handle =
                    engine.submit(engine.prepare(make()), fixed_output(8),
                                  ninfer::OutputConsumerMode::Streaming, observation);
                result = handle.wait(&sink);
            } else {
                result = engine.generate(engine.prepare(make()), fixed_output(8));
            }
        } catch (const std::exception& failure) { error = failure.what(); }
        g_armed.store(false);
        failures += check(runner.finish().has_value(), label + ": the runner failed");
        if (stream && result) {
            failures +=
                check(sink.starts == 1 && sink.deltas_before_start == 0 && sink.first_start &&
                          sink.first_start->reused_prompt_tokens == result->reused_prompt_tokens &&
                          sink.progresses != 0 && sink.inconsistent_progress == 0,
                      label + ": the stream's start or progress disagrees with the "
                              "admission that ran");
        }
        const bool available = engine.is_available();
        const std::uint64_t queued =
            engine.runtime_stats().kv_cache_requeued_requests - queued_before;
        const bool completed = result && result->generated_token_ids.size() == 8;
        if (collision <= 1 || !completed || queued != (armed ? 1U : 0U)) {
            std::cout << label << (armed ? " collision " : " without collision ") << collision + 1
                      << (stream ? " (stream: starts " + std::to_string(sink.starts) +
                                       ", progress " + std::to_string(sink.progresses) + ")"
                                 : std::string())
                      << ": pages taken " << g_taken.load() - taken_before << ", queued again "
                      << queued << ", tokens " << (result ? result->generated_token_ids.size() : 0)
                      << ", reuse path "
                      << (result ? static_cast<int>(result->prefix_reuse_path) : -1) << ", reused "
                      << (result ? result->reused_prompt_tokens : 0) << ", error \"" << error
                      << "\", Engine available " << available << '\n';
        }
        failures += check(g_taken.load() == taken_before + (armed ? 1 : 0),
                          label + ": no reservation started from an empty one while armed");
        failures += check(queued == (armed ? 1U : 0U),
                          label + ": the request whose pages were taken was not queued again once");
        failures += check(completed, label + ": the request did not complete");
        failures += check(available, label + ": the Engine stopped serving");
        if (!available || !completed) { return std::nullopt; }
        answers.push_back(std::move(*result));
    }
    return answers;
}

// The first turn of a conversation that publishes its tools and system prompt as a shared prefix
// (the capture at the tool boundary). Armed, the capture's transaction step finds the Main KV pool
// full; returns the answer's tokens, or nothing when the request failed.
std::optional<std::vector<ninfer::TokenId>> capture_turn(ninfer::Engine& engine, bool armed,
                                                         bool shared_prefixes) {
    g_capture_stage.store(armed ? 1 : 0);
    std::optional<std::vector<ninfer::TokenId>> tokens;
    try {
        tokens = engine
                     .generate(engine.prepare(tool_loop({chunk("1", 12)}, "kv-full-capture",
                                                        ninfer::CacheRetentionHint::LiveSession,
                                                        "testing a tool loop", shared_prefixes)),
                               fixed_output(8))
                     .generated_token_ids;
    } catch (const std::exception& failure) {
        std::cerr << "capture: the first turn failed: " << failure.what() << '\n';
    }
    g_capture_stage.store(0);
    return tokens;
}

int exercise_capture(const char* artifact) {
    // The same turn where the capture succeeds (the tokens), and where no shared prefix is ever
    // captured (what the Engine holds after it: the conversation's own continuation).
    std::optional<std::vector<ninfer::TokenId>> captured;
    std::uint64_t completed = 0;
    {
        ninfer::Engine engine(engine_options(artifact, 2));
        captured  = capture_turn(engine, false, true);
        completed = engine.runtime_stats().active_captures_completed;
    }
    Usage uncaptured;
    {
        ninfer::Engine engine(engine_options(artifact, 0));
        (void)capture_turn(engine, false, false);
        uncaptured = idle_usage(engine);
    }

    ninfer::Engine engine(engine_options(artifact, 2));
    const ninfer::RuntimeStats before                         = engine.runtime_stats();
    const int taken_before                                    = g_taken.load();
    const std::optional<std::vector<ninfer::TokenId>> skipped = capture_turn(engine, true, true);
    const ninfer::RuntimeStats after                          = engine.runtime_stats();
    const bool available                                      = engine.is_available();
    const Usage held                                          = idle_usage(engine);
    std::cout << "capture: pages held " << g_taken.load() - taken_before << ", tokens "
              << (skipped ? skipped->size() : 0U) << ", captures aborted "
              << after.active_captures_aborted - before.active_captures_aborted << ", completed "
              << after.active_captures_completed - before.active_captures_completed
              << " (Engine where the capture succeeds: " << completed << " completed)"
              << ", same tokens as with the capture " << (skipped && skipped == captured)
              << ", Engine available " << available << "; usage after: " << held
              << "; without shared prefixes: " << uncaptured << '\n';
    int failures = check(g_taken.load() == taken_before + 1,
                         "capture: the capture's transaction step did not find the pool full");
    failures += check(skipped && skipped->size() == 8,
                      "capture: the request whose capture found the pool full did not complete");
    failures += check(after.active_captures_aborted > before.active_captures_aborted,
                      "capture: the capture that found the pool full was not skipped");
    failures += check(captured && skipped == captured,
                      "capture: the tokens differ from the same turn with its capture");
    failures += check(available, "capture: the Engine stopped serving");
    if (!available) { return failures; }
    failures += check(held == uncaptured,
                      "capture: the skipped capture left the Engine holding more than the "
                      "conversation's own continuation");
    try {
        const ninfer::GenerationResult next = engine.generate(
            engine.prepare(tool_loop({chunk("1", 12), chunk("2", 6)}, "kv-full-capture",
                                     ninfer::CacheRetentionHint::LiveSession, "testing a tool loop",
                                     true)),
            fixed_output(8));
        failures +=
            check(next.generated_token_ids.size() == 8, "capture: the next turn did not complete");
    } catch (const std::exception& failure) {
        std::cerr << "capture: the next turn failed: " << failure.what() << '\n';
        ++failures;
    }
    return failures;
}

// A Root activation that has nothing in common with any retained conversation.
ninfer::PromptInput other_conversation(std::string_view tag) {
    return tool_loop({chunk("other", 12)}, "kv-full-" + std::string(tag),
                     ninfer::CacheRetentionHint::Disposable, "auditing another log");
}

// Sends `prompt` armed for `collisions` collisions in a row: whether it failed with kv_cache_full
// (or the other error it failed with), how often it was queued again, the pages taken and the
// tokens of an answer it completed.
struct Refused {
    bool kv_cache_full   = false;
    std::uint64_t queued = 0;
    int taken            = 0;
    std::size_t tokens   = 0;
    std::string other_error;
};

Refused send_refused(ninfer::Engine& engine, ninfer::PromptInput prompt, int collisions) {
    Refused out;
    const int taken_before            = g_taken.load();
    const std::uint64_t queued_before = engine.runtime_stats().kv_cache_requeued_requests;
    g_skip.store(0);
    g_again.store(collisions - 1);
    g_armed.store(true);
    try {
        out.tokens = engine.generate(engine.prepare(std::move(prompt)), fixed_output(8))
                         .generated_token_ids.size();
    } catch (const ninfer::RequestError& error) {
        out.kv_cache_full = error.kind() == ninfer::RequestErrorKind::KvCacheFull;
        if (!out.kv_cache_full) { out.other_error = error.what(); }
    } catch (const std::exception& error) { out.other_error = error.what(); }
    g_armed.store(false);
    out.queued = engine.runtime_stats().kv_cache_requeued_requests - queued_before;
    out.taken  = g_taken.load() - taken_before;
    return out;
}

// After a refusal the same request, unarmed, must complete.
int sent_again(ninfer::Engine& engine, const std::string& label, ninfer::PromptInput prompt) {
    try {
        const std::size_t tokens =
            engine.generate(engine.prepare(std::move(prompt)), fixed_output(8))
                .generated_token_ids.size();
        return check(tokens == 8, label + ": the request sent again did not complete");
    } catch (const std::exception& error) {
        std::cerr << label << ": the request sent again failed: " << error.what() << '\n';
        return 1;
    }
}

// Nothing runs: the shortage cannot come from a running lease, so the request fails at once.
int exercise_alone(const char* artifact) {
    ninfer::Engine engine(engine_options(artifact));
    const Refused refused = send_refused(engine, other_conversation("alone"), 1);
    const bool available  = engine.is_available();
    std::cout << "alone: pages taken " << refused.taken << ", queued again " << refused.queued
              << ", kv_cache_full " << refused.kv_cache_full << ", tokens " << refused.tokens
              << ", other error \"" << refused.other_error << "\", Engine available " << available
              << '\n';
    int failures = check(refused.taken == 1, "alone: the activation did not find the pool full");
    failures +=
        check(refused.queued == 0, "alone: the request was queued again while nothing was running");
    failures += check(refused.kv_cache_full, "alone: the request did not fail with kv_cache_full");
    failures += check(available, "alone: the Engine stopped serving");
    if (!available) { return failures; }
    return failures + sent_again(engine, "alone", other_conversation("alone"));
}

// Three runners finish one after the other; the request collides at every attempt: queued again
// after the first two, with runners still decoding, then refused with kv_cache_full while the
// third still runs.
int exercise_limit(const char* artifact) {
    ninfer::EngineOptions options = engine_options(artifact);
    options.max_concurrency       = 4;
    options.max_pending_requests  = 4;
    ninfer::Engine engine(options);
    int failures = 0;
    Refused refused;
    {
        Runner first(engine, kRunnerTokens / 3U, "limit-1");
        Runner second(engine, kRunnerTokens * 2U / 3U, "limit-2");
        Runner third(engine, kRunnerTokens, "limit-3");
        failures += check(wait_decoding(engine, 3), "limit: the runners did not start decoding");
        refused = send_refused(engine, other_conversation("limit"), 3);
        failures +=
            check(first.finish() && second.finish() && third.finish(), "limit: a runner failed");
    }
    const bool available = engine.is_available();
    std::cout << "limit: pages taken " << refused.taken << ", queued again " << refused.queued
              << ", kv_cache_full " << refused.kv_cache_full << ", tokens " << refused.tokens
              << ", other error \"" << refused.other_error << "\", Engine available " << available
              << '\n';
    failures += check(refused.taken == 3, "limit: the request did not collide three times");
    failures += check(refused.queued == 2, "limit: the request was not queued again exactly twice");
    failures +=
        check(refused.kv_cache_full, "limit: the third collision did not fail with kv_cache_full");
    failures += check(available, "limit: the Engine stopped serving");
    if (!available) { return failures; }
    return failures + sent_again(engine, "limit", other_conversation("limit"));
}

int exercise_stream(const char* artifact) {
    ninfer::Engine engine(engine_options(artifact));
    const std::string session = "kv-full-stream";

    // The first turn of a conversation runs (a running request's context is not a fork source):
    // the branch is first admitted from Root, collides, waits for that turn to finish and is
    // admitted again as a fork of the conversation it left in the cache.
    std::optional<ninfer::GenerationResult> source;
    std::string source_error;
    ninfer::GenerationHandle source_handle =
        engine.submit(engine.prepare(tool_loop({chunk("1", 12)}, session,
                                               ninfer::CacheRetentionHint::LiveSession)),
                      fixed_output(kRunnerTokens));
    std::thread source_thread([&] {
        try {
            source = source_handle.wait();
        } catch (const std::exception& error) { source_error = error.what(); }
    });
    int failures = check(wait_decoding(engine, 1), "stream: the first turn did not start decoding");

    const std::uint64_t queued_before = engine.runtime_stats().kv_cache_requeued_requests;
    ninfer::GenerationObservationOptions observation;
    observation.prompt_progress = true;
    observation.live_timings    = true;
    RecordingSink sink;
    std::optional<ninfer::GenerationResult> result;
    std::string error;
    g_skip.store(0);
    g_again.store(0);
    g_armed.store(true);
    try {
        ninfer::GenerationHandle handle = engine.submit(
            engine.prepare(tool_loop({chunk("1", 12), chunk("2", 6)}, session + "-branch",
                                     ninfer::CacheRetentionHint::Disposable)),
            fixed_output(8), ninfer::OutputConsumerMode::Streaming, observation);
        result = handle.wait(&sink);
    } catch (const std::exception& failure) { error = failure.what(); }
    g_armed.store(false);
    source_thread.join();
    const std::uint64_t queued = engine.runtime_stats().kv_cache_requeued_requests - queued_before;
    std::cout << "stream: queued again " << queued << ", starts " << sink.starts << " (reused "
              << (sink.first_start ? sink.first_start->reused_prompt_tokens : 0)
              << "), answer reused " << (result ? result->reused_prompt_tokens : 0) << " of "
              << (result ? result->prompt.prompt_tokens : 0) << " (reuse path "
              << (result ? static_cast<int>(result->prefix_reuse_path) : -1)
              << "), progress events " << sink.progresses << " (inconsistent "
              << sink.inconsistent_progress << "), first turn "
              << (source ? source->generated_token_ids.size() : 0) << " tokens, error \"" << error
              << source_error << "\"\n";
    failures += check(source && source_error.empty(), "stream: the first turn failed");
    failures += check(queued == 1, "stream: the request was not queued again once");
    failures += check(result && result->generated_token_ids.size() == 8,
                      "stream: the request did not complete");
    failures += check(result && result->reused_prompt_tokens != 0,
                      "stream: the request admitted again did not fork the finished turn");
    failures += check(sink.starts == 1 && sink.deltas_before_start == 0,
                      "stream: the stream did not start exactly once before its output");
    failures += check(result && sink.first_start &&
                          sink.first_start->reused_prompt_tokens == result->reused_prompt_tokens,
                      "stream: the stream's start does not carry the reuse of the admission that "
                      "ran");
    failures += check(sink.progresses != 0 && sink.inconsistent_progress == 0,
                      "stream: prompt progress disagrees with the stream's start");
    failures += check(engine.is_available(), "stream: the Engine stopped serving");
    return failures;
}

// The fewest chunk lines whose prompt (built by `make`) reaches `tokens`.
template <class Make>
std::optional<std::uint32_t> lines_for(const ninfer::Engine& engine, Make&& make,
                                       std::uint32_t tokens) {
    for (std::uint32_t lines = 1; lines <= 512; ++lines) {
        if (engine.count_tokens(make(lines)) >= tokens) { return lines; }
    }
    return std::nullopt;
}

int exercise_restore(const char* artifact) {
    ninfer::Engine engine(engine_options(artifact, 0, false, true));
    const std::uint32_t capacity_pages = engine.memory_summary().kv_capacity / 64U;
    const std::string session          = "kv-full-restore";
    // A long system prompt: the turn closure the branch reuses (system, tools and task) holds
    // about half the pool, so that restoring it costs less than computing it again.
    const auto role = [](std::uint32_t sentences) {
        std::string text = "testing a tool loop";
        for (std::uint32_t sentence = 0; sentence < sentences; ++sentence) {
            text += ". Sentence " + std::to_string(sentence) + " says to keep every key in order";
        }
        return text;
    };
    const std::optional<std::uint32_t> sentences = lines_for(
        engine,
        [&](std::uint32_t count) {
            return tool_loop({}, session, ninfer::CacheRetentionHint::LiveSession, role(count));
        },
        capacity_pages * 64U / 2U);
    if (!sentences) {
        std::cerr << "restore: could not size the system prompt\n";
        return 1;
    }
    const std::string long_role           = role(*sentences);
    const ninfer::GenerationResult source = engine.generate(
        engine.prepare(tool_loop({chunk("1", 2)}, session, ninfer::CacheRetentionHint::LiveSession,
                                 long_role)),
        fixed_output(8));
    const Usage held = idle_usage(engine);

    // A disposable request that needs nearly the whole pool: its pressure moves the source's KV
    // to the Host tier.
    const auto pressure_prompt = [&](std::uint32_t lines) {
        return tool_loop({chunk("p", lines)}, session + "-pressure",
                         ninfer::CacheRetentionHint::Disposable, "auditing another log");
    };
    const std::optional<std::uint32_t> pressure_lines =
        lines_for(engine, pressure_prompt, (capacity_pages - 3U) * 64U);
    if (!pressure_lines) {
        std::cerr << "restore: could not size the pressure request\n";
        return 1;
    }
    const ninfer::RuntimeStats before_pressure = engine.runtime_stats();
    (void)engine.generate(engine.prepare(pressure_prompt(*pressure_lines)), fixed_output(8));
    const ninfer::RuntimeStats after_pressure = engine.runtime_stats();
    const std::uint64_t moved                 = after_pressure.pressure_private_owners_degraded -
                                before_pressure.pressure_private_owners_degraded;
    std::cout << "restore: pool " << capacity_pages << " pages, source "
              << source.prompt.prompt_tokens << " prompt tokens holding " << held.main_pages
              << " pages; pressure request moved " << moved << " conversation(s) to the Host\n";
    int failures = check(moved != 0, "restore: the pressure did not move the source to the Host");

    // The branch restores the source from the Host (the first reservation from no pages), then its
    // prefix fork reserves the growth one boundary later and finds the pool full.
    const auto branch = [&]() {
        return tool_loop({chunk("1", 2), chunk("2", 6)}, session + "-branch",
                         ninfer::CacheRetentionHint::Disposable, long_role);
    };
    const std::uint64_t restored_before = engine.runtime_stats().main_kv_h2d_pages;
    const std::optional<std::vector<ninfer::GenerationResult>> queued =
        send_collided(engine, "restore", branch, 1, true, failures, 1);
    const std::uint64_t restored = engine.runtime_stats().main_kv_h2d_pages - restored_before;
    std::cout << "restore: the collided branch restored " << restored << " pages from the Host\n";
    failures +=
        check(restored != 0, "restore: the branch did not restore the source from the Host");
    failures +=
        check(queued && queued->front().prefix_reuse_path != ninfer::PrefixReusePath::Root &&
                  queued->front().reused_prompt_tokens * 4U >= source.prompt.prompt_tokens,
              "restore: the branch queued again did not fork the retained conversation");
    if (!engine.is_available()) { return failures; }
    try {
        const ninfer::GenerationResult again =
            engine.generate(engine.prepare(branch()), fixed_output(8));
        std::cout << "restore: sent again, reuse path " << static_cast<int>(again.prefix_reuse_path)
                  << ", reused " << again.reused_prompt_tokens << '\n';
        failures += check(again.generated_token_ids.size() == 8 &&
                              again.prefix_reuse_path != ninfer::PrefixReusePath::Root &&
                              again.reused_prompt_tokens * 4U >= source.prompt.prompt_tokens,
                          "restore: the branch sent again did not fork the retained conversation");
    } catch (const std::exception& error) {
        std::cerr << "restore: the branch sent again failed: " << error.what() << '\n';
        ++failures;
    }
    return failures;
}

// The source turn of a retained conversation, then the collided request `collisions` times (armed
// or not), on an Engine of its own. Returns the Engine's usage once idle after them, the answers,
// and the path the same request takes when sent again; nothing when a check failed.
struct Sequence {
    std::vector<ninfer::GenerationResult> answers;
    Usage usage;
};

std::optional<Sequence> run_sequence(const char* artifact, std::string_view variant, bool armed,
                                     int& failures) {
    ninfer::Engine engine(engine_options(artifact, 0, variant == "backend"));
    const std::string label   = std::string(variant) + (armed ? "" : " (reference)");
    const std::string session = std::string("kv-full-") + std::string(variant);
    const std::vector<std::string> first{chunk("1", 12)};

    const ninfer::GenerationResult source = engine.generate(
        engine.prepare(tool_loop(first, session, ninfer::CacheRetentionHint::LiveSession)),
        fixed_output(8));
    failures += check(source.generated_token_ids.size() == 8 &&
                          source.prefix_reuse_path == ninfer::PrefixReusePath::Root,
                      label + ": the source turn did not complete from Root");

    // The request whose reservation finds the pool full.
    const auto collided = [&]() {
        if (variant == "activation" || variant == "backend") {
            // Nothing in common with the retained conversation: a Root activation.
            return tool_loop({chunk("other", 12)}, session + "-other",
                             ninfer::CacheRetentionHint::Disposable, "auditing another log");
        }
        std::vector<std::string> branch = first;
        branch.push_back(chunk("2", 6));
        if (variant == "consume") {
            return tool_loop(branch, session, ninfer::CacheRetentionHint::LiveSession);
        }
        return tool_loop(branch, session + "-branch", ninfer::CacheRetentionHint::Disposable);
    };
    // backend: the Main KV activation passes, the Backend KV one finds its pool full. consume: the
    // first attempt truncates the source to its turn closure before the activation fails.
    std::optional<std::vector<ninfer::GenerationResult>> answers =
        send_collided(engine, label, collided, 8, armed, failures, variant == "backend" ? 1 : 0);
    if (!answers) { return std::nullopt; }
    const ninfer::GenerationResult& queued = answers->front();
    if (variant == "fork" || variant == "consume") {
        failures += check(queued.prefix_reuse_path != ninfer::PrefixReusePath::Root &&
                              queued.reused_prompt_tokens != 0,
                          label + ": the collided request did not reuse the retained conversation");
    } else {
        failures += check(queued.prefix_reuse_path == ninfer::PrefixReusePath::Root,
                          label + ": the collided request was not a Root activation");
    }
    Sequence out{.answers = std::move(*answers), .usage = idle_usage(engine)};
    std::cout << label << ": 8 requests, usage after them: " << out.usage << '\n';

    // The retained conversation continues from its context (after the consumed turn, from that).
    std::vector<std::string> next = first;
    next.push_back(chunk(variant == "consume" ? "2" : "2b", 6));
    if (variant == "consume") { next.push_back(chunk("3", 6)); }
    const ninfer::GenerationResult followup = engine.generate(
        engine.prepare(tool_loop(next, session, ninfer::CacheRetentionHint::LiveSession)),
        fixed_output(8));
    std::cout << label << ": follow-up reused " << followup.reused_prompt_tokens << " of "
              << followup.prompt.prompt_tokens << " prompt tokens\n";
    failures +=
        check(followup.generated_token_ids.size() == 8 && followup.reused_prompt_tokens != 0,
              label + ": the retained conversation did not continue from its context");

    return out;
}

// The collided requests must leave what the same requests leave on an Engine where nothing
// collides (a lost lane, page, lease or StateImage shows), with the same tokens.
int exercise(const char* artifact, std::string_view variant) {
    if (variant == "capture") { return exercise_capture(artifact); }
    if (variant == "alone") { return exercise_alone(artifact); }
    if (variant == "limit") { return exercise_limit(artifact); }
    if (variant == "stream") { return exercise_stream(artifact); }
    if (variant == "restore") { return exercise_restore(artifact); }
    int failures                            = 0;
    const std::optional<Sequence> collided  = run_sequence(artifact, variant, true, failures);
    const std::optional<Sequence> reference = run_sequence(artifact, variant, false, failures);
    if (!collided || !reference) { return failures + 1; }
    failures += check(collided->usage == reference->usage,
                      std::string(variant) + ": the collisions left the Engine's usage different "
                                             "from the same requests without collisions");
    bool same_tokens = collided->answers.size() == reference->answers.size();
    for (std::size_t index = 0; same_tokens && index < collided->answers.size(); ++index) {
        same_tokens = collided->answers[index].generated_token_ids ==
                      reference->answers[index].generated_token_ids;
    }
    failures += check(same_tokens, std::string(variant) + ": the requests queued again answered "
                                                          "differently from the same requests "
                                                          "without collisions");
    return failures;
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_TEST_QWEN4_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "skip: NINFER_TEST_QWEN4_ARTIFACT is not set\n";
        return 77;
    }
    const char* selected = std::getenv("NINFER_TEST_KV_FULL");
    const std::vector<std::string_view> all{"activation", "fork",  "consume", "backend", "restore",
                                            "capture",    "alone", "limit",   "stream"};
    std::vector<std::string_view> variants = all;
    if (selected != nullptr && *selected != '\0') {
        const std::string_view name(selected);
        if (std::find(all.begin(), all.end(), name) == all.end()) {
            std::cerr << "NINFER_TEST_KV_FULL must be activation, fork, consume, backend, restore, "
                         "capture, alone, limit or stream\n";
            return 2;
        }
        variants = {name};
    }
    try {
        if (const auto shortfall = ninfer::test::single_device_shortfall(
                artifact, ninfer::models::load_options(engine_options(artifact, 2, true, true)))) {
            std::cout << "skip: " << *shortfall << '\n';
            return 77;
        }
        int failures = 0;
        for (const std::string_view variant : variants) { failures += exercise(artifact, variant); }
        if (failures != 0) { return 1; }
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
    std::cout << "OK KV pool full: the request is queued again and completes while others run, or "
                 "fails alone with kv_cache_full, or skips its capture; the Engine keeps serving\n";
    return 0;
}
