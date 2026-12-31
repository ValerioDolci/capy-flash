// Qwen4Exp (Qwen3.8-Flash-Next) at tensor-parallel width 2: a prompt chunk that fails inside its
// MoE exchange leaves the packed exchange free for the next prompt. Needs
// NINFER_TEST_QWEN4_ARTIFACT (the synthetic artifact of tools/capy_flash/make_test_artifact.sh)
// and two CUDA devices; skips (77) otherwise.
//
// At tp 2 a prompt chunk's MoE layer sums the ranks' FP32 partials through the HostExchange by
// column groups (TextForward::moe_combine): begin_sum_f32, each rank's columns, finish_sum_f32. A
// failure between begin and finish must abandon the open call (OpenExchangeSum); otherwise every
// later prefill throws "begin_sum_f32 while a call is open". The failure is injected with link-time
// wrappers: ops::moe_accumulate_shared, which the shared expert's owner calls inside that window,
// throws once when armed and only while a call is open; the wrappers of HostExchange::
// begin_sum_f32, finish_sum_f32, abandon_sum_f32, columns_ready and combine_columns track the open
// call and record its route, payload, shapes, groups and combines. The wrappers affect only this
// test executable; the production path has no fault hooks.
//
// Default mode is the forced-pinned route (NINFER_TP_HOST_EXCHANGE=1) with FP16. --direct-fp16
// unsets the forced-host selector, leaves elastic KV disabled and requires the Engine's effective
// peer access and "direct peer copies" route. --direct-int8 is its explicit INT8 form and requires
// the exact direct INT8 startup suffix and actual INT8 begin payloads. --payload-isolation checks
// per-Program resolver precedence and isolation across serial pinned Engines. --disk-payload-cache
// checks that a stored prefix is reusable only with the same resolved codec. --sliced-mixer ROUTE
// PAYLOAD witnesses the production sliced MixerTail trace on the verified four-layer fn4 fixture.
// --xdump-witness ROUTE PAYLOAD runs eager prefill with isolated TFDUMP/XDUMP directories and
// asserts the emitted MoE/mixer rank partials while the packed exchange still finishes. Modes that
// select the direct route skip (77) when the pair cannot establish direct peer access.
#include "models/require_peer_access.h"
#include "ninfer/engine.h"
#include "ninfer/ops/allreduce.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <unistd.h>

namespace {

void clear_test_environment() {
    // The test selects its own Qwen4 diagnostics and validation settings. Snapshot names
    // before unsetting them, since unsetenv can move entries in environ.
    std::vector<std::string> names;
    for (char** entry = environ; *entry != nullptr; ++entry) {
        const std::string_view variable(*entry);
        if (variable.starts_with("NINFER_QWEN4_")) {
            names.emplace_back(variable.substr(0, variable.find('=')));
        }
    }
    for (const auto& name : names) { unsetenv(name.c_str()); }
    for (const char* name : {"NINFER_TP_AR_PAYLOAD", "NINFER_TP_HOST_EXCHANGE",
                             "NINFER_TP_PEER_OVERLAP", "NINFER_TP_RANK_PROBE"}) {
        unsetenv(name);
    }
}

class ScratchDirectory {
public:
    explicit ScratchDirectory(const char* name) {
        const char* configured = std::getenv("NINFER_TEST_SCRATCH_DIR");
        const auto root        = configured != nullptr && *configured != '\0'
                                     ? std::filesystem::path(configured)
                                     : std::filesystem::temp_directory_path();
        std::string pattern    = (root / name).string();
        if (::mkdtemp(pattern.data()) == nullptr) {
            throw std::runtime_error("cannot create test directory: " + pattern);
        }
        path = std::move(pattern);
    }

    ~ScratchDirectory() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }

    ScratchDirectory(const ScratchDirectory&)            = delete;
    ScratchDirectory& operator=(const ScratchDirectory&) = delete;

    std::filesystem::path path;
};

std::atomic<bool> g_armed{false};
std::atomic<bool> g_open{false};
std::atomic<int> g_injected{0};
std::atomic<int> g_abandoned_open{0};
std::atomic<int> g_opens{0};
std::atomic<int> g_finishes{0};
std::atomic<int> g_open_moe{0};
std::atomic<int> g_open_pinned{0};
std::atomic<int> g_open_direct{0};
std::atomic<int> g_open_fp16{0};
std::atomic<int> g_open_int8{0};

struct CallTrace {
    bool direct            = false;
    int configured_payload = -1; // 0 fp16, 1 int8
    int begin_payload      = -1;
    std::int64_t rows      = 0;
    std::int64_t columns   = 0;
    bool has_bf16_out      = false;
    std::array<std::vector<std::pair<std::int64_t, std::int64_t>>, 2> groups;
    std::vector<std::int64_t> combines;
    std::vector<bool> combine_results;
    bool saw_moe_shared = false;
    bool finished       = false;
    bool abandoned      = false;
};

std::mutex g_trace_mutex;
bool g_trace_open = false;
CallTrace g_current;
std::vector<CallTrace> g_finished;

constexpr const char* kInjected = "injected: MoE shared-expert accumulation failed (test)";

void reset_test_state() {
    g_armed.store(false);
    g_open.store(false);
    g_injected.store(0);
    g_abandoned_open.store(0);
    g_opens.store(0);
    g_finishes.store(0);
    g_open_moe.store(0);
    g_open_pinned.store(0);
    g_open_direct.store(0);
    g_open_fp16.store(0);
    g_open_int8.store(0);
    std::lock_guard<std::mutex> lock(g_trace_mutex);
    g_trace_open = false;
    g_current    = CallTrace{};
    g_finished.clear();
}

const char* payload_text(int payload) { return payload == 1 ? "int8" : "fp16"; }

std::string format_groups(const CallTrace& trace, int rank) {
    std::ostringstream out;
    out << "[";
    for (std::size_t i = 0; i < trace.groups[rank].size(); ++i) {
        if (i != 0) { out << ","; }
        out << "(" << trace.groups[rank][i].first << "," << trace.groups[rank][i].second << ")";
    }
    out << "]";
    return out.str();
}

std::string format_combines(const CallTrace& trace) {
    std::ostringstream out;
    out << "[";
    for (std::size_t i = 0; i < trace.combines.size(); ++i) {
        if (i != 0) { out << ","; }
        out << trace.combines[i] << ":"
            << (i < trace.combine_results.size() && trace.combine_results[i] ? "true" : "false");
    }
    out << "]";
    return out.str();
}

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

} // namespace

extern "C" {
// bool ninfer::ops::HostExchange::begin_sum_f32(const std::array<Tensor, 2>&,
//     const std::array<Tensor, 2>&, const std::array<Tensor, 2>*, Payload, const ExecutionContext&)
bool __real__ZN6ninfer3ops12HostExchange13begin_sum_f32ERKSt5arrayINS_6TensorELm2EES6_PS5_NS1_7PayloadERKNS_16ExecutionContextE(
    ninfer::ops::HostExchange* self, const std::array<ninfer::Tensor, 2>& partial,
    const std::array<ninfer::Tensor, 2>& staging, const std::array<ninfer::Tensor, 2>* bf16_out,
    ninfer::ops::HostExchange::Payload payload, const ninfer::ExecutionContext& ec);
void __real__ZN6ninfer3ops12HostExchange14finish_sum_f32Ev(ninfer::ops::HostExchange* self);
void __real__ZN6ninfer3ops12HostExchange15abandon_sum_f32Ev(ninfer::ops::HostExchange* self);
void __real__ZN6ninfer3ops12HostExchange13columns_readyEill(ninfer::ops::HostExchange* self,
                                                            int rank, std::int64_t first,
                                                            std::int64_t count);
bool __real__ZN6ninfer3ops12HostExchange15combine_columnsEl(ninfer::ops::HostExchange* self,
                                                            std::int64_t count);
void __real__ZN6ninfer3ops21moe_accumulate_sharedERKNS_6TensorES3_RS1_P11CUstream_st(
    const ninfer::Tensor& shared_gate, const ninfer::Tensor& shared, ninfer::Tensor& partial,
    cudaStream_t stream);

bool __wrap__ZN6ninfer3ops12HostExchange13begin_sum_f32ERKSt5arrayINS_6TensorELm2EES6_PS5_NS1_7PayloadERKNS_16ExecutionContextE(
    ninfer::ops::HostExchange* self, const std::array<ninfer::Tensor, 2>& partial,
    const std::array<ninfer::Tensor, 2>& staging, const std::array<ninfer::Tensor, 2>* bf16_out,
    ninfer::ops::HostExchange::Payload payload, const ninfer::ExecutionContext& ec) {
    const bool opened =
        __real__ZN6ninfer3ops12HostExchange13begin_sum_f32ERKSt5arrayINS_6TensorELm2EES6_PS5_NS1_7PayloadERKNS_16ExecutionContextE(
            self, partial, staging, bf16_out, payload, ec);
    if (opened) {
        g_open.store(true);
        g_opens.fetch_add(1);
        if (self->direct_columns()) {
            g_open_direct.fetch_add(1);
        } else {
            g_open_pinned.fetch_add(1);
        }
        if (payload == ninfer::ops::HostExchange::Payload::FP16) {
            g_open_fp16.fetch_add(1);
        } else {
            g_open_int8.fetch_add(1);
        }
        std::lock_guard<std::mutex> lock(g_trace_mutex);
        CallTrace trace;
        trace.direct = self->direct_columns();
        trace.configured_payload =
            self->payload() == ninfer::ops::HostExchange::Payload::INT8 ? 1 : 0;
        trace.begin_payload = payload == ninfer::ops::HostExchange::Payload::INT8 ? 1 : 0;
        trace.rows          = partial[0].ne[0];
        trace.columns       = trace.rows > 0 ? partial[0].numel() / trace.rows : 0;
        trace.has_bf16_out  = bf16_out != nullptr;
        g_current           = std::move(trace);
        g_trace_open        = true;
    }
    return opened;
}

void __wrap__ZN6ninfer3ops12HostExchange14finish_sum_f32Ev(ninfer::ops::HostExchange* self) {
    __real__ZN6ninfer3ops12HostExchange14finish_sum_f32Ev(self);
    if (g_open.exchange(false)) { g_finishes.fetch_add(1); }
    std::lock_guard<std::mutex> lock(g_trace_mutex);
    if (g_trace_open) {
        g_current.finished = true;
        g_finished.push_back(g_current);
        g_trace_open = false;
    }
}

// noexcept in the class: the wrapper must not throw either.
void __wrap__ZN6ninfer3ops12HostExchange15abandon_sum_f32Ev(ninfer::ops::HostExchange* self) {
    if (g_open.exchange(false)) { g_abandoned_open.fetch_add(1); }
    {
        std::lock_guard<std::mutex> lock(g_trace_mutex);
        if (g_trace_open) {
            g_current.abandoned = true;
            g_finished.push_back(g_current);
            g_trace_open = false;
        }
    }
    __real__ZN6ninfer3ops12HostExchange15abandon_sum_f32Ev(self);
}

void __wrap__ZN6ninfer3ops12HostExchange13columns_readyEill(ninfer::ops::HostExchange* self,
                                                            int rank, std::int64_t first,
                                                            std::int64_t count) {
    __real__ZN6ninfer3ops12HostExchange13columns_readyEill(self, rank, first, count);
    std::lock_guard<std::mutex> lock(g_trace_mutex);
    if (g_trace_open && rank >= 0 && rank < 2) {
        g_current.groups[static_cast<std::size_t>(rank)].push_back({first, count});
    }
}

bool __wrap__ZN6ninfer3ops12HostExchange15combine_columnsEl(ninfer::ops::HostExchange* self,
                                                            std::int64_t count) {
    const bool result = __real__ZN6ninfer3ops12HostExchange15combine_columnsEl(self, count);
    std::lock_guard<std::mutex> lock(g_trace_mutex);
    if (g_trace_open) {
        g_current.combines.push_back(count);
        g_current.combine_results.push_back(result);
    }
    return result;
}

void __wrap__ZN6ninfer3ops21moe_accumulate_sharedERKNS_6TensorES3_RS1_P11CUstream_st(
    const ninfer::Tensor& shared_gate, const ninfer::Tensor& shared, ninfer::Tensor& partial,
    cudaStream_t stream) {
    if (g_open.load()) {
        g_open_moe.fetch_add(1);
        {
            std::lock_guard<std::mutex> lock(g_trace_mutex);
            if (g_trace_open) { g_current.saw_moe_shared = true; }
        }
        if (g_armed.exchange(false)) {
            g_injected.fetch_add(1);
            throw std::runtime_error(kInjected);
        }
    }
    __real__ZN6ninfer3ops21moe_accumulate_sharedERKNS_6TensorES3_RS1_P11CUstream_st(
        shared_gate, shared, partial, stream);
}
} // extern "C"

namespace {

ninfer::EngineOptions base_engine_options(const char* artifact) {
    ninfer::EngineOptions options;
    options.artifact_path          = artifact;
    options.purpose                = ninfer::EnginePurpose::CausalScoring;
    options.routed_experts.backend = ninfer::RoutedExpertBackend::Mapped;
    options.kv_cache               = ninfer::KvCacheStorage::BFloat16;
    options.prefill_chunk          = 128;
    options.max_context            = 256;
    options.kv_capacity            = ninfer::KvCapacityPolicy::explicit_capacity(256);
    options.tp                     = 2;
    options.devices                = {0, 1};
    options.elastic_kv.enabled     = false;
    return options;
}

// 160 tokens: one full 128-column prompt chunk and a 32-column one.
std::vector<ninfer::TokenId> prompt() {
    std::vector<ninfer::TokenId> ids(160);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i] = static_cast<ninfer::TokenId>(1000 + (i * 37) % 4000);
    }
    return ids;
}

std::vector<ninfer::TokenId> prompt_of_size(std::size_t count) {
    std::vector<ninfer::TokenId> ids(count);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i] = static_cast<ninfer::TokenId>(1000 + (i * 37) % 4000);
    }
    return ids;
}

int run_moe_exchange_abandon_witness(const char* artifact, bool direct, bool int8_payload,
                                     bool explicit_payload, const char* success_line) {
    if (direct) {
        unsetenv("NINFER_TP_HOST_EXCHANGE");
    } else {
        setenv("NINFER_TP_HOST_EXCHANGE", "1", 1);
    }
    reset_test_state();
    int failures = 0;
    try {
        ninfer::EngineOptions options = base_engine_options(artifact);
        if (direct) { options.allow_peer_access = true; }
        if (explicit_payload) { options.lossy_prefill.tp_ar_payload_int8 = int8_payload; }
        ninfer::Engine engine(options);
        const std::vector<ninfer::TokenId> ids = prompt();
        if (direct) {
            const ninfer::LoadSummary load = engine.load_summary();
            failures += check(load.peer_access,
                              "direct mode requires effective peer access from the Engine");
            if (int8_payload) {
                failures +=
                    check(load.tp_eager_transport == "direct peer copies | prefill payload: int8",
                          "direct INT8 mode did not report the exact direct INT8 suffix: " +
                              load.tp_eager_transport);
            } else {
                failures += check(load.tp_eager_transport.rfind("direct peer copies", 0) == 0,
                                  "direct FP16 mode did not select the direct peer copies route: " +
                                      load.tp_eager_transport);
            }
        }

        const auto check_route = [&](const char* stage) {
            int bad         = 0;
            const int opens = g_opens.load();
            if (opens <= 0) {
                std::cerr << "FAIL: " << stage << ": no packed exchange opened\n";
                return 1;
            }
            if (g_open_pinned.load() + g_open_direct.load() != opens) {
                std::cerr << "FAIL: " << stage << ": route counts do not sum to opens\n";
                ++bad;
            }
            if (direct) {
                if (g_open_direct.load() != opens || g_open_pinned.load() != 0) {
                    std::cerr << "FAIL: " << stage << ": expected only DirectColumns packed opens ("
                              << g_open_direct.load() << " direct, " << g_open_pinned.load()
                              << " pinned of " << opens << ")\n";
                    ++bad;
                }
            } else if (g_open_pinned.load() != opens || g_open_direct.load() != 0) {
                std::cerr << "FAIL: " << stage << ": expected only pinned packed opens ("
                          << g_open_pinned.load() << " pinned, " << g_open_direct.load()
                          << " direct of " << opens << ")\n";
                ++bad;
            }
            if (int8_payload) {
                if (g_open_int8.load() != opens || g_open_fp16.load() != 0) {
                    std::cerr << "FAIL: " << stage << ": expected INT8 begin payload ("
                              << g_open_int8.load() << " int8, " << g_open_fp16.load()
                              << " fp16 of " << opens << ")\n";
                    ++bad;
                }
            } else if (g_open_fp16.load() != opens || g_open_int8.load() != 0) {
                std::cerr << "FAIL: " << stage << ": expected FP16 begin payload ("
                          << g_open_fp16.load() << " fp16, " << g_open_int8.load() << " int8 of "
                          << opens << ")\n";
                ++bad;
            }
            return bad;
        };

        const std::vector<float> first  = engine.score_tokens(ids, 1);
        const std::vector<float> second = engine.score_tokens(ids, 1);
        failures += check(!first.empty() && first == second,
                          "two scorings of one prompt differ: the comparison after the failure "
                          "cannot be exact");
        failures += check(g_opens.load() > 0, "clean scoring opened no packed exchange");
        failures += check(g_finishes.load() == g_opens.load(),
                          "clean scoring did not finish every packed exchange");
        failures +=
            check(g_abandoned_open.load() == 0, "clean scoring abandoned a packed exchange");
        failures += check(g_open_moe.load() > 0,
                          "clean scoring did not observe an open MoE shared-expert accumulation");
        failures += check(!g_open.load(), "a packed exchange is open after clean scoring");
        failures += check_route("clean scoring");
        const int open_shared_before = g_open_moe.load();

        g_armed.store(true);
        std::string error;
        try {
            (void)engine.score_tokens(ids, 1);
        } catch (const std::exception& e) { error = e.what(); }
        g_armed.store(false);
        std::cout << "injected MoE failure: " << (error.empty() ? "none" : error) << '\n';
        failures += check(g_injected.load() == 1,
                          "the fault was not injected inside an open MoE exchange (is the "
                          "HostExchange attached?)");
        failures += check(error.find(kInjected) != std::string::npos,
                          "the scoring did not fail with the injected error");
        failures += check(g_open_moe.load() > open_shared_before,
                          "the injected fault was not observed inside an open MoE exchange");
        failures += check(g_abandoned_open.load() == 1,
                          "the failed chunk did not abandon its open MoE exchange");
        failures += check(!g_open.load(), "a HostExchange call is still open after the failure");
        failures += check_route("failed scoring");

        std::vector<float> after;
        try {
            after = engine.score_tokens(ids, 1);
        } catch (const std::exception& e) {
            std::cerr << "scoring after the failure: " << e.what() << '\n';
        }
        failures += check(after == first,
                          "the scoring after a failed MoE exchange does not reproduce the scores "
                          "before it");
        failures += check(!g_open.load(), "a packed exchange is open after recovery scoring");
        failures += check(g_open_moe.load() > open_shared_before + 1,
                          "recovery scoring did not observe an open MoE shared-expert "
                          "accumulation");
        failures += check(g_opens.load() == g_finishes.load() + g_abandoned_open.load(),
                          "packed exchange opens do not equal finishes plus abandonments");
        failures += check_route("recovery scoring");
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        failures += 1;
    }
    if (failures == 0) { std::cout << success_line << '\n'; }
    return failures;
}

int verify_engine_suffix(const char* label, const ninfer::Engine& engine, bool expect_int8) {
    const std::string expected =
        std::string("pinned host exchange | prefill payload: ") + (expect_int8 ? "int8" : "fp16");
    const ninfer::LoadSummary load = engine.load_summary();
    int failures                   = 0;
    failures += check(load.tp_eager_transport == expected,
                      std::string(label) + ": startup route '" + load.tp_eager_transport +
                          "', expected '" + expected + "'");
    return failures;
}

// The counters/trace of one scoring request: every finished call is paired with a successful
// begin, uses the expected payload, and covers every column on both ranks; at least one grouped
// MoE (shared-expert callback) and one unsliced mixer (no MoE and no MixerTail combine) execute.
int verify_payload_calls(const char* label, bool expect_int8) {
    std::lock_guard<std::mutex> lock(g_trace_mutex);
    int failures       = 0;
    const int expected = expect_int8 ? 1 : 0;
    failures += check(!g_open.load(), std::string(label) + ": a packed call is still open");
    failures += check(g_abandoned_open.load() == 0,
                      std::string(label) + ": an abandoned packed call was recorded");
    failures += check(g_opens.load() == g_finishes.load(),
                      std::string(label) + ": packed opens do not equal finishes");
    failures += check(!g_trace_open, std::string(label) + ": trace still open");
    failures += check(g_finished.size() == static_cast<std::size_t>(g_opens.load()),
                      std::string(label) + ": finished trace count differs from opens");
    int moe_calls   = 0;
    int mixer_calls = 0;
    for (const CallTrace& trace : g_finished) {
        if (trace.abandoned || !trace.finished) {
            failures += check(false, std::string(label) + ": incomplete trace");
            continue;
        }
        failures += check(trace.begin_payload == expected && trace.configured_payload == expected,
                          std::string(label) +
                              ": payload mismatch (begin=" + payload_text(trace.begin_payload) +
                              " configured=" + payload_text(trace.configured_payload) + ")");
        failures += check(trace.rows == 2560, std::string(label) + ": unexpected packed rows " +
                                                  std::to_string(trace.rows));
        failures += check(trace.has_bf16_out, std::string(label) + ": missing BF16 output");
        for (int rank = 0; rank < 2; ++rank) {
            std::int64_t next = 0;
            for (const auto& [first, count] : trace.groups[rank]) {
                if (first != next || count < 0) {
                    failures += check(false, std::string(label) + ": unbalanced column groups");
                    break;
                }
                next += count;
            }
            failures +=
                check(next == trace.columns, std::string(label) + ": rank " + std::to_string(rank) +
                                                 " groups do not cover the width");
        }
        if (trace.saw_moe_shared) {
            ++moe_calls;
            failures += check(trace.combines.empty(),
                              std::string(label) + ": MoE call unexpectedly combined columns");
        } else if (trace.combines.empty()) {
            ++mixer_calls;
            failures += check(trace.columns > 0 && trace.columns <= 2048,
                              std::string(label) + ": unsliced mixer width " +
                                  std::to_string(trace.columns));
        }
    }
    failures += check(moe_calls > 0, std::string(label) + ": no grouped MoE call executed");
    failures += check(mixer_calls > 0, std::string(label) + ": no unsliced mixer call executed");
    return failures;
}

int run_payload_isolation(const char* artifact) {
    int failures = 0;
    setenv("NINFER_TP_HOST_EXCHANGE", "1", 1);
    unsetenv("NINFER_TP_AR_PAYLOAD");

    // Explicit INT8 over env fp16, then remove the env after construction: the Program snapshot
    // keeps executing INT8 for later requests.
    setenv("NINFER_TP_AR_PAYLOAD", "fp16", 1);
    {
        ninfer::EngineOptions options            = base_engine_options(artifact);
        options.lossy_prefill.tp_ar_payload_int8 = true;
        ninfer::Engine engine(options);
        failures += verify_engine_suffix("explicit int8 over env fp16", engine, true);
        reset_test_state();
        const std::vector<float> first = engine.score_tokens(prompt(), 1);
        failures += check(!first.empty(), "payload isolation: empty clean score");
        failures += verify_payload_calls("explicit int8 over env fp16", true);
        unsetenv("NINFER_TP_AR_PAYLOAD");
        reset_test_state();
        const std::vector<float> second = engine.score_tokens(prompt(), 1);
        failures += check(!second.empty(), "payload isolation: empty post-env score");
        failures += verify_payload_calls("explicit int8 after env removal", true);
        failures += verify_engine_suffix("explicit int8 after env removal", engine, true);
    }
    unsetenv("NINFER_TP_AR_PAYLOAD");

    // After the INT8 Engine is destroyed, an unset later Program executes default FP16.
    {
        ninfer::EngineOptions options = base_engine_options(artifact);
        ninfer::Engine engine(options);
        failures += verify_engine_suffix("unset later program", engine, false);
        reset_test_state();
        const std::vector<float> scores = engine.score_tokens(prompt(), 1);
        failures += check(!scores.empty(), "payload isolation: empty default score");
        failures += verify_payload_calls("unset later program", false);
    }

    // Explicit FP16 over an invalid environment value succeeds without consulting it.
    setenv("NINFER_TP_AR_PAYLOAD", "bogus", 1);
    {
        ninfer::EngineOptions options            = base_engine_options(artifact);
        options.lossy_prefill.tp_ar_payload_int8 = false;
        try {
            ninfer::Engine engine(options);
            failures += verify_engine_suffix("explicit fp16 over invalid env", engine, false);
            reset_test_state();
            const std::vector<float> scores = engine.score_tokens(prompt(), 1);
            failures += check(!scores.empty(), "payload isolation: empty explicit fp16 score");
            failures += verify_payload_calls("explicit fp16 over invalid env", false);
        } catch (const std::exception& error) {
            failures +=
                check(false, std::string("explicit fp16 over invalid env threw: ") + error.what());
        }
    }

    // A consulted invalid environment value is rejected with the exact configuration error.
    {
        bool threw       = false;
        bool exact_error = false;
        std::string message;
        try {
            ninfer::EngineOptions options = base_engine_options(artifact);
            ninfer::Engine engine(options);
            (void)engine;
        } catch (const std::invalid_argument& error) {
            threw       = true;
            message     = error.what();
            exact_error = message == "NINFER_TP_AR_PAYLOAD must be fp16 or int8";
        } catch (const std::exception& error) { message = error.what(); }
        failures += check(threw, "consulted invalid env did not throw");
        failures += check(exact_error, "consulted invalid env error '" + message +
                                           "' is not the exact configuration error");
    }
    unsetenv("NINFER_TP_AR_PAYLOAD");
    return failures;
}

int run_disk_payload_cache(const char* artifact) {
    try {
        const ScratchDirectory scratch("ninfer-qwen4-tp2-disk-XXXXXX");
        ninfer::EngineOptions options        = base_engine_options(artifact);
        options.purpose                      = ninfer::EnginePurpose::Generation;
        options.use_cuda_graph               = false;
        options.prefill_chunk                = 3072;
        options.max_context                  = 8192;
        options.kv_capacity                  = ninfer::KvCapacityPolicy::explicit_capacity(8192);
        options.routed_experts.backend       = ninfer::RoutedExpertBackend::Resident;
        options.context_cache.disk_directory = scratch.path;
        options.context_cache.disk_capacity_bytes = std::uint64_t{64} << 20;
        options.context_cache.disk_min_free_bytes = 1;
        options.context_cache.disk_idle_ms        = 0;

        ninfer::RequestOptions request;
        request.execution.requested_output_tokens = 1;
        request.execution.sampling.temperature    = 0.0F;
        request.stop.include_model_defaults       = false;
        request.output.raw                        = true;

        constexpr std::size_t saved_tokens = 4608; // Above the disk tier's minimum frontier.
        const auto run                     = [&](std::size_t tokens, bool persist) {
            ninfer::Engine engine(options);
            auto result = engine.generate(engine.prepare_tokens(prompt_of_size(tokens)), request);
            if (persist) { engine.persist_context_cache(); }
            std::cout << engine.load_summary().tp_eager_transport << ": resumed "
                      << result.disk_resumed_prompt_tokens << " of " << tokens << " tokens\n";
            return result.disk_resumed_prompt_tokens;
        };

        options.allow_peer_access = false;
        int failures = check(run(saved_tokens, true) == 0, "new disk cache unexpectedly resumed");
        // Use direct P2P for the same-payload read when available.
        options.lossy_prefill.tp_ar_payload_int8 = false;
        options.allow_peer_access                = true;
        failures += check(run(saved_tokens + 32, false) == saved_tokens,
                          "explicit FP16 did not resume the default-FP16 checkpoint");
        options.lossy_prefill.tp_ar_payload_int8 = true;
        options.allow_peer_access                = false;
        failures += check(run(saved_tokens + 32, false) == 0,
                          "INT8 resumed a checkpoint written with FP16");
        return failures;
    } catch (const std::exception& error) {
        std::cerr << "disk payload cache error: " << error.what() << '\n';
        return 1;
    }
}

// One sliced MixerTail arm on the verified four-layer fn4 fixture: route and payload are explicit
// arguments, the real text prefill handles 3072 predictors in one chunk and only the final target
// needs a score.
int run_sliced_mixer(const char* artifact, const std::string& route, const std::string& payload) {
    const bool direct   = route == "direct";
    const bool int8     = payload == "int8";
    const int requested = int8 ? 1 : 0;
    int failures        = 0;
    try {
        ninfer::EngineOptions options = base_engine_options(artifact);
        options.use_cuda_graph        = false;
        options.prefill_chunk         = 3072;
        options.max_context           = 4096;
        options.kv_capacity           = ninfer::KvCapacityPolicy::explicit_capacity(4096);
        options.allow_peer_access     = direct;
        options.lossy_prefill.tp_ar_payload_int8 = int8;
        ninfer::Engine engine(options);
        const ninfer::LoadSummary load         = engine.load_summary();
        const ninfer::MemorySummary mem        = engine.memory_summary();
        const ninfer::EngineOptions& effective = engine.options();
        const std::string expected_route =
            std::string(direct ? "direct peer copies" : "pinned host exchange") +
            " | prefill payload: " + payload;
        std::cerr << "sliced mixer startup route='" << load.tp_eager_transport << "' expected='"
                  << expected_route << "' base_prefill_chunk=" << mem.base_prefill_chunk
                  << " prefill_chunk=" << mem.prefill_chunk
                  << " effective_prefill_chunk=" << effective.prefill_chunk << '\n';
        failures += check(mem.base_prefill_chunk == 3072 && mem.prefill_chunk == 3072 &&
                              effective.prefill_chunk == 3072,
                          "sliced mixer: planned prefill width is not 3072 (base=" +
                              std::to_string(mem.base_prefill_chunk) +
                              " planned=" + std::to_string(mem.prefill_chunk) +
                              " effective=" + std::to_string(effective.prefill_chunk) + ")");
        failures += check(load.tp_eager_transport == expected_route,
                          "sliced mixer: startup route '" + load.tp_eager_transport +
                              "' expected '" + expected_route + "'");
        if (direct) {
            failures += check(load.peer_access && !load.peer_access_disabled,
                              "sliced mixer direct arm lacks Engine-effective peer access");
        } else {
            failures += check(!load.peer_access && load.peer_access_disabled,
                              "sliced mixer pinned arm is not configured-disabled peer access");
        }

        reset_test_state();
        const std::vector<ninfer::TokenId> ids = prompt_of_size(3073);
        const std::vector<float> scores        = engine.score_tokens(ids, 3072);
        failures += check(scores.size() == 1,
                          "sliced mixer: expected one score, got " + std::to_string(scores.size()));
        if (scores.size() == 1) {
            failures += check(std::isfinite(scores[0]), "sliced mixer: score is not finite");
        }

        std::vector<CallTrace> traces;
        std::vector<CallTrace> mixers;
        {
            std::lock_guard<std::mutex> lock(g_trace_mutex);
            traces = g_finished;
            failures += check(!g_trace_open, "sliced mixer: trace still open");
            failures += check(!g_open.load(), "sliced mixer: packed call still open");
            failures += check(g_abandoned_open.load() == 0,
                              "sliced mixer: an abandoned packed call was recorded");
            failures += check(g_opens.load() == g_finishes.load(),
                              "sliced mixer: opens do not equal finishes");
            failures += check(traces.size() == static_cast<std::size_t>(g_opens.load()),
                              "sliced mixer: finished trace count differs from opens");
        }
        for (const CallTrace& trace : traces) {
            failures +=
                check(trace.finished && !trace.abandoned, "sliced mixer: incomplete packed trace");
            failures += check(trace.direct == direct, "sliced mixer: route mismatch in trace");
            failures +=
                check(trace.begin_payload == requested && trace.configured_payload == requested,
                      "sliced mixer: payload mismatch in trace");
            if (!trace.combines.empty()) { mixers.push_back(trace); }
        }
        failures += check(mixers.size() == 4, "sliced mixer: expected four finished mixer traces, "
                                              "got " +
                                                  std::to_string(mixers.size()));
        for (std::size_t index = 0; index < mixers.size(); ++index) {
            const CallTrace& trace = mixers[index];
            std::cerr << "sliced mixer trace #" << (index + 1)
                      << " route=" << (trace.direct ? "direct" : "pinned")
                      << " payload=" << payload_text(trace.begin_payload) << " rows=" << trace.rows
                      << " width=" << trace.columns
                      << " bf16_out=" << (trace.has_bf16_out ? "yes" : "no")
                      << " groups0=" << format_groups(trace, 0)
                      << " groups1=" << format_groups(trace, 1)
                      << " combines=" << format_combines(trace)
                      << " finished=" << (trace.finished ? "yes" : "no") << '\n';
            failures += check(trace.finished && !trace.abandoned,
                              "sliced mixer: mixer trace is not finished");
            failures += check(trace.rows == 2560 && trace.columns == 3072,
                              "sliced mixer: mixer shape " + std::to_string(trace.rows) + "x" +
                                  std::to_string(trace.columns));
            failures += check(trace.has_bf16_out, "sliced mixer: mixer trace lacks BF16 output");
            failures += check(trace.direct == direct, "sliced mixer: mixer route mismatch");
            failures +=
                check(trace.begin_payload == requested && trace.configured_payload == requested,
                      "sliced mixer: mixer payload/selection mismatch");
            const std::vector<std::pair<std::int64_t, std::int64_t>> expected_groups = {
                {0, 2048}, {2048, 1024}};
            for (int rank = 0; rank < 2; ++rank) {
                failures += check(trace.groups[rank] == expected_groups,
                                  "sliced mixer: rank " + std::to_string(rank) +
                                      " groups differ from (0,2048),(2048,1024)");
            }
            if (int8) {
                failures += check(trace.combines == std::vector<std::int64_t>{2048} &&
                                      trace.combine_results == std::vector<bool>{false},
                                  "sliced mixer: INT8 must refuse the first combine and finish");
            } else {
                failures += check(trace.combines == std::vector<std::int64_t>{2048, 1024} &&
                                      trace.combine_results == std::vector<bool>{true, true},
                                  "sliced mixer: FP16 combines must succeed for 2048 then 1024");
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "sliced mixer error: " << error.what() << '\n';
        failures += 1;
    }
    return failures;
}

// Checks one XDUMP rank .npy file written by Qwen4TfDump::capture_exchange: numpy magic, '<f4'
// dtype, the declared (rows * kept,) shape and the exact writer file size.
int validate_xdump_npy(const std::filesystem::path& path, std::int64_t elements) {
    static const char kMagic[8] = {'\x93', 'N', 'U', 'M', 'P', 'Y', '\x01', '\x00'};
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "FAIL: xdump witness: missing rank file " << path.string() << '\n';
        return 1;
    }
    char magic[8] = {};
    in.read(magic, sizeof(magic));
    if (in.gcount() != static_cast<std::streamsize>(sizeof(magic)) ||
        std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
        std::cerr << "FAIL: xdump witness: bad numpy magic in " << path.string() << '\n';
        return 1;
    }
    unsigned char length_bytes[2] = {};
    in.read(reinterpret_cast<char*>(length_bytes), 2);
    if (in.gcount() != 2) {
        std::cerr << "FAIL: xdump witness: truncated numpy header in " << path.string() << '\n';
        return 1;
    }
    const std::size_t header_length = static_cast<std::size_t>(length_bytes[0]) |
                                      (static_cast<std::size_t>(length_bytes[1]) << 8);
    std::string header(header_length, '\0');
    in.read(header.data(), static_cast<std::streamsize>(header_length));
    if (in.gcount() != static_cast<std::streamsize>(header_length)) {
        std::cerr << "FAIL: xdump witness: truncated numpy header text in " << path.string()
                  << '\n';
        return 1;
    }
    int failures = 0;
    if (header.find("'descr': '<f4'") == std::string::npos) {
        std::cerr << "FAIL: xdump witness: numpy dtype is not <f4 in " << path.string() << '\n';
        ++failures;
    }
    if (header.find("'fortran_order': False") == std::string::npos) {
        std::cerr << "FAIL: xdump witness: numpy array is not C order in " << path.string() << '\n';
        ++failures;
    }
    const std::string shape = "'shape': (" + std::to_string(elements) + ",)";
    if (header.find(shape) == std::string::npos) {
        std::cerr << "FAIL: xdump witness: numpy shape is not " << elements << " in "
                  << path.string() << '\n';
        ++failures;
    }
    in.seekg(0, std::ios::end);
    const std::streamoff file_size = in.tellg();
    const auto expected =
        static_cast<std::streamoff>(10 + header_length) + static_cast<std::streamoff>(elements) * 4;
    if (file_size != expected) {
        std::cerr << "FAIL: xdump witness: file size " << file_size << " != writer size "
                  << expected << " in " << path.string() << '\n';
        ++failures;
    }
    return failures;
}

// One XDUMP witness arm on the verified four-layer fn4 fixture: eager prefill with isolated
// TFDUMP/XDUMP directories records the pre-sum FP32 MoE and mixer rank partials while the packed
// exchange still begins and finishes on the requested route and payload with no fallback.
int run_xdump_witness(const char* artifact, const std::string& route, const std::string& payload) {
    const bool direct   = route == "direct";
    const bool int8     = payload == "int8";
    const int requested = int8 ? 1 : 0;
    int failures        = 0;
    try {
        const ScratchDirectory scratch("ninfer-qwen4-tp2-xdump-XXXXXX");
        const auto tensors  = scratch.path / "tensors";
        const auto partials = scratch.path / "partials";
        setenv("NINFER_QWEN4_TFDUMP", tensors.c_str(), 1);
        setenv("NINFER_QWEN4_XDUMP", partials.c_str(), 1);
        setenv("NINFER_QWEN4_TFDUMP_LAYERS", "none", 1);
        setenv("NINFER_QWEN4_TFDUMP_LOGITS", "0", 1);
        setenv("NINFER_QWEN4_XDUMP_STRIDE", "16", 1);

        ninfer::EngineOptions options = base_engine_options(artifact);
        options.use_cuda_graph        = false;
        options.prefill_chunk         = 3072;
        options.max_context           = 4096;
        options.kv_capacity           = ninfer::KvCapacityPolicy::explicit_capacity(4096);
        options.allow_peer_access     = direct;
        options.lossy_prefill.tp_ar_payload_int8 = int8;
        ninfer::Engine engine(options);
        const ninfer::LoadSummary load = engine.load_summary();
        const std::string expected_route =
            std::string(direct ? "direct peer copies" : "pinned host exchange") +
            " | prefill payload: " + payload;
        failures += check(load.tp_eager_transport == expected_route,
                          "xdump witness: startup route '" + load.tp_eager_transport +
                              "' expected '" + expected_route + "'");
        if (direct) {
            failures += check(load.peer_access && !load.peer_access_disabled,
                              "xdump witness direct arm lacks Engine-effective peer access");
        } else {
            failures += check(!load.peer_access && load.peer_access_disabled,
                              "xdump witness pinned arm is not configured-disabled peer access");
        }

        reset_test_state();
        const std::vector<ninfer::TokenId> ids = prompt_of_size(3073);
        const std::vector<float> scores        = engine.score_tokens(ids, 3072);
        failures += check(scores.size() == 1, "xdump witness: expected one score, got " +
                                                  std::to_string(scores.size()));
        if (scores.size() == 1) {
            failures += check(std::isfinite(scores[0]), "xdump witness: score is not finite");
        }

        {
            std::lock_guard<std::mutex> lock(g_trace_mutex);
            failures += check(!g_trace_open, "xdump witness: trace still open");
            failures += check(!g_open.load(), "xdump witness: packed call still open");
            failures += check(g_abandoned_open.load() == 0,
                              "xdump witness: an abandoned packed call was recorded");
            failures += check(g_opens.load() > 0, "xdump witness: no packed exchange opened");
            failures += check(g_finishes.load() == g_opens.load(),
                              "xdump witness: opens do not equal finishes");
            failures += check(g_open_moe.load() > 0,
                              "xdump witness: no open MoE shared-expert accumulation observed");
            if (direct) {
                failures +=
                    check(g_open_direct.load() == g_opens.load() && g_open_pinned.load() == 0,
                          "xdump witness: expected only direct packed opens");
            } else {
                failures +=
                    check(g_open_pinned.load() == g_opens.load() && g_open_direct.load() == 0,
                          "xdump witness: expected only pinned packed opens");
            }
            if (int8) {
                failures += check(g_open_int8.load() == g_opens.load() && g_open_fp16.load() == 0,
                                  "xdump witness: expected only INT8 begin payloads");
            } else {
                failures += check(g_open_fp16.load() == g_opens.load() && g_open_int8.load() == 0,
                                  "xdump witness: expected only FP16 begin payloads");
            }
            failures += check(g_finished.size() == static_cast<std::size_t>(g_opens.load()),
                              "xdump witness: finished trace count differs from opens");
            for (const CallTrace& trace : g_finished) {
                failures += check(trace.finished && !trace.abandoned,
                                  "xdump witness: incomplete packed trace");
                failures += check(trace.direct == direct, "xdump witness: route mismatch in trace");
                failures +=
                    check(trace.begin_payload == requested && trace.configured_payload == requested,
                          "xdump witness: payload mismatch or fallback in trace");
            }
        }

        failures += check(std::filesystem::is_directory(tensors),
                          "xdump witness: isolated TFDUMP directory is missing");
        failures += check(std::filesystem::is_directory(partials),
                          "xdump witness: isolated XDUMP directory is missing");
        const std::filesystem::path index_path = partials / "index.tsv";
        std::ifstream index(index_path);
        failures += check(static_cast<bool>(index), "xdump witness: partials/index.tsv is missing");
        bool seen[4][2] = {};
        if (index) {
            std::string line;
            int line_number = 0;
            while (std::getline(index, line)) {
                ++line_number;
                if (line.empty()) { continue; }
                std::istringstream fields(line);
                int layer = 0;
                std::string site;
                int first_position = 0;
                std::int64_t rows  = 0;
                std::int64_t kept  = 0;
                std::string dtype;
                int first = 0;
                if (!(fields >> layer >> site >> first_position >> rows >> kept >> dtype >>
                      first)) {
                    failures += check(false, "xdump witness: malformed index row " +
                                                 std::to_string(line_number));
                    continue;
                }
                std::string trailing;
                if (fields >> trailing) {
                    failures += check(false, "xdump witness: extra fields in index row " +
                                                 std::to_string(line_number));
                }
                if (site != "mix" && site != "moe") {
                    failures += check(false, "xdump witness: unknown site '" + site +
                                                 "' in index row " + std::to_string(line_number));
                    continue;
                }
                failures +=
                    check(rows == 2560, "xdump witness: index row rows=" + std::to_string(rows) +
                                            " expected 2560");
                failures += check(dtype == "f32",
                                  "xdump witness: index row dtype=" + dtype + " expected f32");
                failures +=
                    check(kept > 0, "xdump witness: index row kept=" + std::to_string(kept) +
                                        " is not positive");
                if (layer >= 0 && layer < 4) { seen[layer][site == "mix" ? 0 : 1] = true; }
                for (int rank = 0; rank < 2; ++rank) {
                    char name[64];
                    std::snprintf(name, sizeof(name), "L%02d_%s_p%06d_r%d.npy", layer, site.c_str(),
                                  first_position, rank);
                    failures += validate_xdump_npy(partials / name, rows * kept);
                }
            }
        }
        for (int layer = 0; layer < 4; ++layer) {
            failures += check(seen[layer][0], "xdump witness: missing mix record for layer " +
                                                  std::to_string(layer));
            failures += check(seen[layer][1], "xdump witness: missing moe record for layer " +
                                                  std::to_string(layer));
        }
    } catch (const std::exception& error) {
        std::cerr << "xdump witness error: " << error.what() << '\n';
        failures += 1;
    }
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    enum class Mode {
        Default,
        DirectFp16,
        DirectInt8,
        PayloadIsolation,
        DiskPayloadCache,
        SlicedMixer,
        XdumpWitness
    };
    const auto usage = [&] {
        std::cerr
            << "usage: " << argv[0]
            << " [--direct-fp16 | --direct-int8 | --payload-isolation | --disk-payload-cache | "
               "--sliced-mixer <pinned|direct> <fp16|int8> | "
               "--xdump-witness <pinned|direct> <fp16|int8>]\n";
        return 2;
    };
    Mode mode = Mode::Default;
    std::string route_arg;
    std::string payload_arg;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--direct-fp16") {
            mode = Mode::DirectFp16;
        } else if (arg == "--direct-int8") {
            mode = Mode::DirectInt8;
        } else if (arg == "--payload-isolation") {
            mode = Mode::PayloadIsolation;
        } else if (arg == "--disk-payload-cache") {
            mode = Mode::DiskPayloadCache;
        } else if (arg == "--sliced-mixer" || arg == "--xdump-witness") {
            if (i + 2 >= argc) { return usage(); }
            route_arg   = argv[++i];
            payload_arg = argv[++i];
            if ((route_arg != "pinned" && route_arg != "direct") ||
                (payload_arg != "fp16" && payload_arg != "int8")) {
                return usage();
            }
            mode = arg == "--sliced-mixer" ? Mode::SlicedMixer : Mode::XdumpWitness;
        } else {
            return usage();
        }
    }
    const char* artifact = std::getenv("NINFER_TEST_QWEN4_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "skip: NINFER_TEST_QWEN4_ARTIFACT is not set\n";
        return 77;
    }
    const std::string artifact_path(artifact);
    artifact = artifact_path.c_str();
    clear_test_environment();
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) {
        std::cout << "skip: two CUDA devices are required\n";
        return 77;
    }
    const bool direct_mode =
        mode == Mode::DirectFp16 || mode == Mode::DirectInt8 ||
        ((mode == Mode::SlicedMixer || mode == Mode::XdumpWitness) && route_arg == "direct");
    if (direct_mode) {
        try {
            ninfer::ExecutionContext execution({0, 1});
            const int skip = ninfer::test::require_direct_peer_access(execution);
            if (skip != 0) { return skip; }
        } catch (const std::exception& error) {
            std::cerr << "FAIL: direct peer access preflight: " << error.what() << '\n';
            return 1;
        }
    }
    int failures = 0;
    switch (mode) {
    case Mode::Default:
        failures = run_moe_exchange_abandon_witness(artifact, /*direct=*/false,
                                                    /*int8_payload=*/false,
                                                    /*explicit_payload=*/false,
                                                    "OK qwen4 tp2 MoE exchange abandon");
        break;
    case Mode::DirectFp16:
        failures = run_moe_exchange_abandon_witness(
            artifact, /*direct=*/true,
            /*int8_payload=*/false,
            /*explicit_payload=*/false, "OK qwen4 tp2 direct fp16 MoE exchange abandon");
        break;
    case Mode::DirectInt8:
        failures = run_moe_exchange_abandon_witness(
            artifact, /*direct=*/true,
            /*int8_payload=*/true,
            /*explicit_payload=*/true, "OK qwen4 tp2 direct int8 MoE exchange abandon");
        break;
    case Mode::PayloadIsolation:
        failures = run_payload_isolation(artifact);
        if (failures == 0) { std::cout << "OK qwen4 tp2 payload isolation\n"; }
        break;
    case Mode::DiskPayloadCache:
        failures = run_disk_payload_cache(artifact);
        if (failures == 0) { std::cout << "OK qwen4 tp2 disk payload cache\n"; }
        break;
    case Mode::SlicedMixer:
        failures = run_sliced_mixer(artifact, route_arg, payload_arg);
        if (failures == 0) {
            std::cout << "OK qwen4 tp2 sliced mixer " << route_arg << " " << payload_arg << '\n';
        }
        break;
    case Mode::XdumpWitness:
        failures = run_xdump_witness(artifact, route_arg, payload_arg);
        if (failures == 0) {
            std::cout << "OK qwen4 tp2 xdump witness " << route_arg << " " << payload_arg << '\n';
        }
        break;
    }
    return failures != 0 ? 1 : 0;
}
