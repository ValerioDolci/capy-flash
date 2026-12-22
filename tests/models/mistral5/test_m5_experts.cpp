// GPU test of the Mistral 5 routed-expert backends (execution/m5_experts.h): the offload backend's
// window protocol, the slot cache it drives (fills, hits, misses) and the host executor it hands
// the misses to, and the resident backend, over synthetic expert banks of the real geometry (512
// experts of 768/4096 mxfp4 per layer, pinned and mapped host memory). Two cache layers: layer 0
// stands for the Text layers, layer 1 for the MTP layer (text_layers = 1: called several times per
// window, observed at end_window). Adapted from
// tests/models/qwen3_5/test_qwen4_offload_experts.cpp.
//
// Oracle: M5MappedExperts over the same banks (the reference route: the relu2 Ops reading every
// expert in place, slot = expert id), itself qualified against FP64 by ninfer_moe_relu2_test. An
// expert computed from a device slot runs the same kernels on a byte-identical copy, so a column
// whose experts are all resident must match bit for bit; an expert computed on the CPU has the same
// math and roundings with another order of the FP32 sums, so a column computed on the CPU is
// compared with a bound (kCpuRelativeBound).
//
// Checks:
//   - lifecycle: begin twice / end or observe without a window are refused, abandon closes;
//   - prompt window: every route missing, the CPU computes it, decide_prompt inserts the routed
//     experts, the fills land (freeze_after_prompt waits for them) and publish at the next window;
//   - decode window: resident experts are device hits (bit-exact against the oracle), a column of
//     non-resident experts is computed on the CPU;
//   - an executor failure (an expert id the host bank does not hold) fails the window and every
//     later one instead of silently dropping the CPU experts;
//   - the routing log of the MTP layer: every window observes exactly its own calls;
//   - the expert trace keeps every publish of a window whose MTP layer runs several times;
//   - columns that route nothing (ids -1) are not counted as tokens by the cache policy;
//   - the resident backend gives the oracle's bits (decode and prompt widths, TP2 partitions).
// Exit 77 without a CUDA device or AVX2.

#include "core/settled_copy.h"
#include "core/arena.h"
#include "core/device.h"
#include "models/mistral5/execution/m5_experts.h"
#include "models/mistral5/m5_layer_profile.h"
#include "ninfer/ops/moe_relu2.h"
#include "ops/host_relu2/host_relu2_executor.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models::mistral5::execution;

constexpr std::int32_t kExperts = 512;
constexpr std::int32_t kTopK    = ops::kMoeM5Nano.top_k;
constexpr std::int32_t kHidden  = ops::kMoeM5Nano.hidden;
constexpr std::int32_t kLayers  = 2; // layer 0: a Text layer, layer 1: the MTP layer
constexpr std::int32_t kSlots   = 16;
constexpr std::int32_t kPrompt  = 12; // largest prompt call (columns)
// Experts holding data (the others are never routed except to provoke a failure).
constexpr std::int32_t kResidentSet = 16;  // experts 0..15: the prompt's experts, made resident
constexpr std::int32_t kMissFirst   = 100; // experts 100..131: never resident
constexpr std::int32_t kMissCount   = 32;
// A column computed on the CPU against the GPU oracle: relative L2 distance of the column. The two
// differ only in the order of the FP32 sums (and, near a BF16 midpoint, in the rounding of an h);
// a partial missing the CPU experts entirely is at distance 1.
constexpr double kCpuRelativeBound = 1e-3;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

std::uint64_t splitmix(std::uint64_t& s) {
    std::uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z               = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z               = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

std::uint16_t to_bf16(float f) {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFU + ((u >> 16) & 1U);
    return static_cast<std::uint16_t>(u >> 16);
}

template <class T>
T* host_mapped(std::size_t count) {
    void* p = nullptr;
    CUDA_CHECK(cudaHostAlloc(&p, count * sizeof(T), cudaHostAllocMapped | cudaHostAllocPortable));
    return static_cast<T*>(p);
}

// One layer's stacked bank in pinned mapped memory. Only the experts the test routes hold data:
// random E2M1 codes and UE8M0 scales 119..123 (finite, deterministic weights).
struct Bank {
    std::array<std::byte*, 4> plane{};
    M5ExpertBank view;

    explicit Bank(std::uint64_t seed) {
        const auto& g               = ops::kMoeM5Nano;
        const std::int64_t bytes[4] = {g.up_code_bytes(), g.up_scale_bytes(), g.down_code_bytes(),
                                       g.down_scale_bytes()};
        for (int q = 0; q < 4; ++q) {
            plane[q] = host_mapped<std::byte>(static_cast<std::size_t>(bytes[q]) * kExperts);
            std::memset(plane[q], q % 2 == 1 ? 127 : 0,
                        static_cast<std::size_t>(bytes[q]) * kExperts);
        }
        std::uint64_t s = seed;
        const auto fill = [&](std::int32_t e) {
            for (int q = 0; q < 4; ++q) {
                auto* p = reinterpret_cast<std::uint8_t*>(plane[q] + bytes[q] * e);
                for (std::int64_t i = 0; i < bytes[q]; i += 8) {
                    std::uint64_t w = splitmix(s);
                    if (q % 2 == 1) { // scale planes: UE8M0 119..123
                        std::uint64_t v = 0;
                        for (int b = 0; b < 8; ++b) {
                            v |= (119ULL + ((w >> (8 * b)) % 5)) << (8 * b);
                        }
                        w = v;
                    }
                    std::memcpy(p + i, &w, 8);
                }
            }
        };
        for (std::int32_t e = 0; e < kResidentSet; ++e) { fill(e); }
        for (std::int32_t e = kMissFirst; e < kMissFirst + kMissCount; ++e) { fill(e); }
        view.bank = ops::Relu2SlotPool{
            .up_codes    = {plane[0], g.up_code_bytes()},
            .up_scales   = {plane[1], g.up_scale_bytes()},
            .down_codes  = {plane[2], g.down_code_bytes()},
            .down_scales = {plane[3], g.down_scale_bytes()},
            .slots       = kExperts,
        };
    }

    ~Bank() {
        for (std::byte* p : plane) { (void)cudaFreeHost(p); }
    }

    Bank(const Bank&)            = delete;
    Bank& operator=(const Bank&) = delete;
};

// Program-owned device memory of the backend (sized for kLayers x kSlots).
struct Memory {
    std::vector<void*> owned;
    M5OffloadExperts::DeviceMemory view;
    Tensor identity;

    Memory() {
        // The slot-major pool, as the Program binds it (the persistent layout's bind_pool).
        auto* pool = static_cast<std::byte*>(
            alloc(static_cast<std::size_t>(M5OffloadExperts::slot_bytes(kLayers) * kSlots)));
        const auto offsets = M5OffloadExperts::slot_plane_offsets();
        for (std::size_t q = 0; q < 4; ++q) { view.pool[q] = pool + offsets[q]; }
        view.table  = static_cast<std::int32_t*>(alloc(sizeof(std::int32_t) * kLayers * kExperts));
        view.reads  = static_cast<std::int32_t*>(alloc(sizeof(std::int32_t) * kTopK * 8));
        auto* table = static_cast<std::int32_t*>(alloc(sizeof(std::int32_t) * kExperts));
        std::vector<std::int32_t> ids(kExperts);
        for (std::int32_t e = 0; e < kExperts; ++e) { ids[e] = e; }
        CUDA_CHECK(ninfer::try_copy_to_device(table, ids.data(), ids.size() * 4));
        identity = Tensor(table, DType::I32, {kExperts});
    }

    void* alloc(std::size_t bytes) {
        void* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, bytes));
        owned.push_back(p);
        return p;
    }

    ~Memory() {
        for (void* p : owned) { (void)cudaFree(p); }
    }
};

// One call's operands: x [768,T] (Gaussian), ids [10,T], weights [10,T] (normalized).
struct Call {
    std::int32_t layer = 0;
    std::vector<std::vector<std::int32_t>> columns; // per column its 10 ids
};

struct Operands {
    Tensor x, ids, weights;
};

Operands upload(WorkspaceArena& work, const Call& call, std::uint64_t seed, cudaStream_t s) {
    const auto T = static_cast<std::int32_t>(call.columns.size());
    std::vector<std::uint16_t> x(static_cast<std::size_t>(kHidden) * T);
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    for (auto& v : x) { v = to_bf16(normal(rng)); }
    std::vector<std::int32_t> ids;
    std::vector<float> weights;
    std::uniform_real_distribution<float> uniform(0.5F, 1.5F);
    for (const auto& column : call.columns) {
        float total = 0.0F;
        std::vector<float> w(kTopK);
        for (auto& v : w) { total += (v = uniform(rng)); }
        for (std::int32_t k = 0; k < kTopK; ++k) {
            ids.push_back(column[static_cast<std::size_t>(k)]);
            weights.push_back(w[static_cast<std::size_t>(k)] / total);
        }
    }
    Operands o;
    o.x       = work.alloc(DType::BF16, {kHidden, T});
    o.ids     = work.alloc(DType::I32, {kTopK, T});
    o.weights = work.alloc(DType::FP32, {kTopK, T});
    CUDA_CHECK(cudaMemcpyAsync(o.x.data, x.data(), x.size() * 2, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(o.ids.data, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(o.weights.data, weights.data(), weights.size() * 4,
                               cudaMemcpyHostToDevice, s));
    return o;
}

std::vector<std::int32_t> experts_from(std::int32_t first, std::int32_t count, std::uint64_t& s) {
    std::vector<std::int32_t> pool(static_cast<std::size_t>(count));
    for (std::int32_t i = 0; i < count; ++i) { pool[static_cast<std::size_t>(i)] = first + i; }
    for (std::size_t i = pool.size() - 1; i > 0; --i) {
        std::swap(pool[i], pool[splitmix(s) % (i + 1)]);
    }
    pool.resize(kTopK);
    return pool;
}

Call make_call(std::int32_t layer, std::int32_t columns, std::int32_t first, std::int32_t count,
               std::uint64_t seed) {
    Call call{layer, {}};
    std::uint64_t s = seed;
    for (std::int32_t t = 0; t < columns; ++t) {
        call.columns.push_back(experts_from(first, count, s));
    }
    return call;
}

struct Fixture {
    cudaStream_t stream = nullptr;
    std::vector<std::unique_ptr<Bank>> banks;
    std::vector<M5ExpertBank> views;
    Memory memory;
    WorkspaceArena work{std::size_t(256) << 20};

    Fixture() {
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        for (std::int32_t l = 0; l < kLayers; ++l) {
            banks.push_back(std::make_unique<Bank>(0x5eed0000ULL + static_cast<std::uint64_t>(l)));
            views.push_back(banks.back()->view);
        }
    }

    ~Fixture() { (void)cudaStreamDestroy(stream); }

    // The Engine's default policy on the fixture's sizes.
    M5OffloadOptions options() const {
        M5OffloadOptions o{RoutedExpertOptions{}};
        o.slots_per_layer     = kSlots;
        o.cpu_threads         = 2;
        o.prompt_tokens       = kPrompt;
        o.text_layers         = 1;
        o.stream_min_tokens   = 0;    // the fixture has no streaming tables
        o.freeze_after_prompt = true; // prompt fills land before the window closes
        return o;
    }

    std::unique_ptr<M5OffloadExperts> make(const M5OffloadOptions& o) {
        return std::make_unique<M5OffloadExperts>(views, o, memory.view, 0, stream);
    }

    // One forward call of a layer (routed() then run(), as TextForward::moe); returns the FP32
    // partial on the host.
    std::vector<float> call(M5RoutedExperts& backend, const Call& c, std::uint64_t seed) {
        auto scope       = work.scope();
        const Operands o = upload(work, c, seed, stream);
        const auto T     = static_cast<std::int32_t>(c.columns.size());
        Tensor partial   = work.alloc(DType::FP32, {kHidden, T});
        const auto& bank = views[static_cast<std::size_t>(c.layer)];
        backend.routed(c.layer, bank, o.x, o.ids, o.weights, work, stream);
        backend.run(c.layer, bank, o.x, o.ids, o.weights, partial, work, stream);
        std::vector<float> out(static_cast<std::size_t>(kHidden) * T);
        CUDA_CHECK(cudaMemcpyAsync(out.data(), partial.data, out.size() * 4, cudaMemcpyDeviceToHost,
                                   stream));
        return out;
    }

    // The oracle partial of the same call.
    std::vector<float> mapped(const Call& c, std::uint64_t seed) {
        M5MappedExperts reference(memory.identity);
        auto out = call(reference, c, seed);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return out;
    }

    // One window of `calls` (in order); returns each call's partial.
    std::vector<std::vector<float>> window(M5OffloadExperts& backend, M5Window kind,
                                           const std::vector<Call>& calls, std::uint64_t seed) {
        backend.begin_window(stream, kind);
        std::vector<std::vector<float>> out;
        try {
            for (std::size_t i = 0; i < calls.size(); ++i) {
                out.push_back(call(backend, calls[i], seed + i));
            }
            backend.observe_window(stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
        } catch (...) {
            (void)cudaStreamSynchronize(stream);
            backend.abandon_window(stream);
            throw;
        }
        backend.end_window(stream);
        return out;
    }
};

double column_distance(const std::vector<float>& a, const std::vector<float>& b, std::int32_t t) {
    double d = 0.0, n = 0.0;
    for (std::int32_t h = 0; h < kHidden; ++h) {
        const std::size_t i = static_cast<std::size_t>(t) * kHidden + h;
        d += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]);
        n += static_cast<double>(b[i]) * b[i];
    }
    return n > 0.0 ? std::sqrt(d / n) : (d > 0.0 ? INFINITY : 0.0);
}

bool column_equal(const std::vector<float>& a, const std::vector<float>& b, std::int32_t t) {
    return std::memcmp(a.data() + static_cast<std::size_t>(t) * kHidden,
                       b.data() + static_cast<std::size_t>(t) * kHidden,
                       kHidden * sizeof(float)) == 0;
}

template <class E, class Body>
bool throws(Body&& body) {
    try {
        body();
    } catch (const E&) { return true; } catch (...) {
        return false;
    }
    return false;
}

void lifecycle(Fixture& f) {
    auto backend        = f.make(f.options());
    M5OffloadExperts& b = *backend;
    check(throws<std::logic_error>([&] { b.end_window(f.stream); }),
          "lifecycle: end without begin");
    check(throws<std::logic_error>([&] { b.observe_window(f.stream); }),
          "lifecycle: observe without begin");
    b.begin_window(f.stream, M5Window::Decode);
    check(throws<std::logic_error>([&] { b.begin_window(f.stream, M5Window::Decode); }),
          "lifecycle: begin twice");
    b.abandon_window(f.stream);
    b.abandon_window(f.stream); // closed: no-op
    b.begin_window(f.stream, M5Window::Prompt);
    b.end_window(f.stream);
    check(b.counters().windows == 2, "lifecycle: two windows fenced (abandon closes its window)");
}

void fills_hits_misses(Fixture& f) {
    M5OffloadOptions o      = f.options();
    o.freeze_after_prompt   = false; // the engine's policy: decode windows are observed too
    o.keep_decode_residency = false; // the prompt's routed experts become resident
    auto backend            = f.make(o);
    M5OffloadExperts& b     = *backend;
    // Prompt window: 12 columns per layer over experts 0..15 (every one routed), nothing resident.
    const std::vector<Call> prompt = {make_call(0, kPrompt, 0, kResidentSet, 11),
                                      make_call(1, kPrompt, 0, kResidentSet, 12)};
    const auto p                   = f.window(b, M5Window::Prompt, prompt, 100);
    const M5OffloadWindowStats w   = b.last_window();
    std::printf("  prompt window: layers %d accesses %lld device_hits %lld missing %lld inserts "
                "%lld fills %lld pending %lld\n",
                w.layers, static_cast<long long>(w.accesses), static_cast<long long>(w.device_hits),
                static_cast<long long>(w.missing), static_cast<long long>(w.inserts),
                static_cast<long long>(w.fills_issued), static_cast<long long>(w.fills_pending));
    check(w.kind == M5Window::Prompt && w.layers == 2 && w.accesses == 2 * kPrompt * kTopK &&
              w.device_hits == 0 && w.missing == 2 * kResidentSet,
          "prompt window: every route counted, none resident, 16 distinct missing per layer");
    check(w.inserts == 2 * kResidentSet && w.fills_issued == 2 * kResidentSet,
          "prompt window: the routed experts are inserted and their fills issued");
    // A fill publishes at the first window that begins after it completed.
    for (int i = 0; i < 2000 && b.counters().published < 2 * kResidentSet; ++i) {
        b.begin_window(f.stream, M5Window::Decode);
        b.end_window(f.stream);
        CUDA_CHECK(cudaStreamSynchronize(f.stream));
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    check(b.counters().published == 2 * kResidentSet, "the prompt's fills were published");
    double worst = 0.0;
    for (std::size_t i = 0; i < prompt.size(); ++i) {
        const auto ref = f.mapped(prompt[i], 100 + i);
        for (std::int32_t t = 0; t < kPrompt; ++t) {
            worst = std::max(worst, column_distance(p[i], ref, t));
        }
    }
    std::printf(
        "  prompt window (all experts on the CPU): worst column distance to the oracle %.4f\n",
        worst);
    check(worst < kCpuRelativeBound, "prompt window: CPU partials within the bound");

    // Decode window: column 0 resident experts only, column 1 experts 100..131 (never resident).
    Call decode{0, {}};
    std::uint64_t s = 21;
    decode.columns.push_back(experts_from(0, kResidentSet, s));
    decode.columns.push_back(experts_from(kMissFirst, kMissCount, s));
    const auto d                  = f.window(b, M5Window::Decode, {decode}, 200);
    const auto ref                = f.mapped(decode, 200);
    const M5OffloadWindowStats dw = b.last_window();
    const double miss             = column_distance(d[0], ref, 1);
    std::printf("  decode window: accesses %lld device_hits %lld missing %lld; resident column "
                "bit-exact %d, CPU column distance %.4f\n",
                static_cast<long long>(dw.accesses), static_cast<long long>(dw.device_hits),
                static_cast<long long>(dw.missing), column_equal(d[0], ref, 0) ? 1 : 0, miss);
    check(dw.accesses == 2 * kTopK && dw.device_hits == kTopK && dw.missing == kTopK,
          "decode window: 10 device hits, 10 distinct CPU experts");
    check(column_equal(d[0], ref, 0),
          "decode window: resident column equals the oracle bit for bit");
    check(miss < kCpuRelativeBound, "decode window: CPU column within the bound");
}

// keep_decode_residency (the default): a prompt window inserts nothing; the decode after it
// inserts up to the post-prompt boost cap (boost_windows / boost_cap, on by default).
void prompt_keeps_residency(Fixture& f) {
    M5OffloadOptions o             = f.options();
    o.freeze_after_prompt          = false;
    auto backend                   = f.make(o);
    M5OffloadExperts& b            = *backend;
    const std::vector<Call> prompt = {make_call(0, kPrompt, 0, kResidentSet, 61),
                                      make_call(1, kPrompt, 0, kResidentSet, 62)};
    const auto p                   = f.window(b, M5Window::Prompt, prompt, 600);
    const M5OffloadWindowStats w   = b.last_window();
    std::printf("  keep: prompt window accesses %lld missing %lld inserts %lld fills %lld\n",
                static_cast<long long>(w.accesses), static_cast<long long>(w.missing),
                static_cast<long long>(w.inserts), static_cast<long long>(w.fills_issued));
    check(w.accesses == 2 * kPrompt * kTopK && w.missing == 2 * kResidentSet,
          "keep: prompt window counted, 16 distinct missing per layer");
    check(w.inserts == 0 && w.fills_issued == 0 && w.fills_pending == 0,
          "keep: the prompt window inserts nothing");
    double worst = 0.0;
    for (std::size_t i = 0; i < prompt.size(); ++i) {
        const auto ref = f.mapped(prompt[i], 600 + i);
        for (std::int32_t t = 0; t < kPrompt; ++t) {
            worst = std::max(worst, column_distance(p[i], ref, t));
        }
    }
    check(worst < kCpuRelativeBound, "keep: prompt CPU partials within the bound");
    Call decode{0, {}};
    std::uint64_t s = 63;
    decode.columns.push_back(experts_from(0, kResidentSet, s));
    (void)f.window(b, M5Window::Decode, {decode}, 700);
    const M5OffloadWindowStats dw = b.last_window();
    check(o.boost_windows > 0 && dw.missing == kTopK && dw.inserts == o.boost_cap,
          "keep: the decode window after it inserts up to the boost cap");
}

// The request's first text chunk decides. Neither kind of prompt inserts during its windows;
// when the first decode window begins, a new conversation (less than half of the prompt restored
// from the cache) applies its routing (ExpertCache::apply_prompt) with at most new_prompt_cap
// targets per layer, and a continuation applies nothing.
void prompt_new_conversation(Fixture& f) {
    for (const bool continuation : {false, true}) {
        M5OffloadOptions o             = f.options();
        o.freeze_after_prompt          = false;
        o.new_prompt_cap               = 4;
        auto backend                   = f.make(o);
        M5OffloadExperts& b            = *backend;
        const std::vector<Call> prompt = {make_call(0, kPrompt, 0, kResidentSet, 71),
                                          make_call(1, kPrompt, 0, kResidentSet, 72)};
        // The chunk starts at 0 (nothing cached) or at 3 * kPrompt of 4 * kPrompt (75 % cached);
        // a second chunk of the same request keeps the request's decision.
        const std::int64_t begin = continuation ? 3 * kPrompt : 0;
        b.prepare_prompt(kPrompt, begin, begin + 2 * kPrompt);
        (void)f.window(b, M5Window::Prompt, prompt, 800);
        const auto w1 = b.last_window();
        b.prepare_prompt(kPrompt, begin + kPrompt, begin + 2 * kPrompt);
        (void)f.window(b, M5Window::Prompt, prompt, 810);
        const auto w2           = b.last_window();
        const std::int64_t from = b.counters().inserts;
        (void)f.window(b, M5Window::Decode, {}, 820);
        const std::int64_t applied = b.counters().inserts - from;
        std::printf("  %s: prompt inserts %lld %lld, applied at the decode %lld\n",
                    continuation ? "continuation" : "new", static_cast<long long>(w1.inserts),
                    static_cast<long long>(w2.inserts), static_cast<long long>(applied));
        check(w1.inserts == 0 && w2.inserts == 0, "prompt windows insert nothing");
        check(continuation ? applied == 0 : applied == 2 * o.new_prompt_cap,
              continuation ? "continuation: nothing applied at the decode"
                           : "new conversation: new_prompt_cap targets per layer at the decode");
    }
    // The default (new_prompt_cap -1): the new conversation's counts reach the frequencies only.
    M5OffloadOptions o    = f.options();
    o.freeze_after_prompt = false;
    check(o.new_prompt_cap == -1, "default: frequencies only");
    auto backend = f.make(o);
    backend->prepare_prompt(kPrompt, 0, kPrompt);
    (void)f.window(
        *backend, M5Window::Prompt,
        {make_call(0, kPrompt, 0, kResidentSet, 91), make_call(1, kPrompt, 0, kResidentSet, 92)},
        900);
    const std::int64_t from = backend->counters().inserts;
    (void)f.window(*backend, M5Window::Decode, {}, 910);
    check(backend->counters().inserts == from, "default: no insertion applied at the decode");
}

void executor_failure(Fixture& f) {
    auto backend        = f.make(f.options());
    M5OffloadExperts& b = *backend;
    // Expert 512 does not exist: the device skips it (out of its table), the host executor throws.
    Call bad{0, {{512, 100, 101, 102, 103, 104, 105, 106, 107, 108}}};
    bool surfaced = false;
    try {
        (void)f.window(b, M5Window::Decode, {bad}, 300);
    } catch (const std::runtime_error& e) {
        surfaced = std::string(e.what()).find("executor failed") != std::string::npos;
        std::printf("  executor failure surfaced: %s\n", e.what());
    }
    check(surfaced, "executor failure: the window that saw it fails");
    const Call good = make_call(0, 1, kMissFirst, kMissCount, 31);
    check(throws<std::runtime_error>([&] { (void)f.window(b, M5Window::Decode, {good}, 301); }),
          "executor failure: every later window fails too");
}

// Records of the routing dump: {window, kind, layer, tokens} then tokens x 10 ids.
struct RouteRecord {
    std::int32_t window = 0, kind = 0, layer = 0, tokens = 0;
    std::vector<std::int32_t> ids;
};

std::vector<RouteRecord> read_routing(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::vector<RouteRecord> out;
    RouteRecord r;
    while (in.read(reinterpret_cast<char*>(&r.window), 16)) {
        r.ids.resize(static_cast<std::size_t>(r.tokens) * kTopK);
        in.read(reinterpret_cast<char*>(r.ids.data()),
                static_cast<std::streamsize>(r.ids.size() * 4));
        out.push_back(r);
    }
    return out;
}

std::vector<std::int32_t> flat_ids(const std::vector<Call>& calls) {
    std::vector<std::int32_t> out;
    for (const Call& c : calls) {
        for (const auto& column : c.columns) {
            out.insert(out.end(), column.begin(), column.end());
        }
    }
    return out;
}

void mtp_routing_log(Fixture& f) {
    const std::string path =
        "/tmp/ninfer_m5_experts_routing_" + std::to_string(::getpid()) + ".bin";
    M5OffloadOptions o = f.options();
    o.routing_path     = path;
    // Window 0 and 1: MTP calls alone (the prefix-reuse bridge); window 2: a full prompt chunk of
    // both layers, then three single-column draft calls of the MTP layer.
    const Call bridge_a           = make_call(1, 3, kMissFirst, kMissCount, 41);
    const Call bridge_b           = make_call(1, 2, kMissFirst, kMissCount, 42);
    const std::vector<Call> chunk = {make_call(0, kPrompt, kMissFirst, kMissCount, 43),
                                     make_call(1, kPrompt, kMissFirst, kMissCount, 44),
                                     make_call(1, 1, kMissFirst, kMissCount, 45),
                                     make_call(1, 1, kMissFirst, kMissCount, 46),
                                     make_call(1, 1, kMissFirst, kMissCount, 47)};
    {
        auto backend = f.make(o);
        (void)f.window(*backend, M5Window::Prompt, {bridge_a}, 400);
        (void)f.window(*backend, M5Window::Prompt, {bridge_b}, 401);
        (void)f.window(*backend, M5Window::Prompt, chunk, 402);
    }
    const auto records = read_routing(path);
    std::remove(path.c_str());
    const auto find = [&](std::int32_t window, std::int32_t layer) -> const RouteRecord* {
        for (const auto& r : records) {
            if (r.window == window && r.layer == layer) { return &r; }
        }
        return nullptr;
    };
    const RouteRecord* a  = find(0, 1);
    const RouteRecord* b  = find(1, 1);
    const RouteRecord* c0 = find(2, 0);
    const RouteRecord* c1 = find(2, 1);
    std::printf("  MTP routing log tokens: bridge %d, bridge %d, chunk text %d, chunk MTP %d\n",
                a ? a->tokens : -1, b ? b->tokens : -1, c0 ? c0->tokens : -1, c1 ? c1->tokens : -1);
    check(a != nullptr && a->ids == flat_ids({bridge_a}),
          "routing log: bridge window 0 observes its call");
    check(b != nullptr && b->ids == flat_ids({bridge_b}),
          "routing log: bridge window 1 observes its own call only (no stale ids)");
    check(c0 != nullptr && c0->ids == flat_ids({chunk[0]}), "routing log: chunk Text layer");
    check(c1 != nullptr && c1->ids == flat_ids({chunk[1], chunk[2], chunk[3], chunk[4]}),
          "routing log: a full chunk's MTP call and its drafts are all observed");
}

double json_number(const std::string& line, const std::string& key) {
    const auto at = line.find("\"" + key + "\":");
    if (at == std::string::npos) { return NAN; }
    return std::stod(line.substr(at + key.size() + 3));
}

void mtp_trace(Fixture& f) {
    const std::string path =
        "/tmp/ninfer_m5_experts_trace_" + std::to_string(::getpid()) + ".jsonl";
    M5OffloadOptions o = f.options();
    o.trace_path       = path;
    // A decode window: the Text layer once, the MTP layer three times (alignment and two drafts),
    // every call with 10 distinct non-resident experts: 4 publishes of 10 CPU experts each.
    const std::vector<Call> calls = {
        make_call(0, 1, kMissFirst, kMissCount, 51), make_call(1, 2, kMissFirst, kMissCount, 52),
        make_call(1, 1, kMissFirst, kMissCount, 53), make_call(1, 1, kMissFirst, kMissCount, 54)};
    std::int64_t expected = 0;
    for (const Call& c : calls) {
        std::vector<std::int32_t> ids = flat_ids({c});
        std::sort(ids.begin(), ids.end());
        expected += std::unique(ids.begin(), ids.end()) - ids.begin();
    }
    {
        auto backend = f.make(o);
        (void)f.window(*backend, M5Window::Decode, calls, 500);
    }
    std::ifstream in(path);
    std::string line;
    double cpu_experts = NAN;
    while (std::getline(in, line)) {
        if (line.find("\"window\":0,") != std::string::npos) {
            cpu_experts = json_number(line, "cpu_experts");
        }
    }
    std::remove(path.c_str());
    std::printf("  trace of an MTP decode window: cpu_experts %.0f (expected %lld)\n", cpu_experts,
                static_cast<long long>(expected));
    check(cpu_experts == static_cast<double>(expected),
          "trace: every publish of the window is recorded (MTP layer called three times)");
}

void unrouted_columns(Fixture& f) {
    M5OffloadOptions o    = f.options();
    o.freeze_after_prompt = false; // decode windows reach the policy
    auto backend          = f.make(o);
    M5OffloadExperts& b   = *backend;
    // A verify-like call of 4 columns of which 2 route nothing (moe_route's invalid columns).
    Call c = make_call(0, 4, kMissFirst, kMissCount, 61);
    c.columns[1].assign(kTopK, -1);
    c.columns[3].assign(kTopK, -1);
    const auto out               = f.window(b, M5Window::Decode, {c}, 600);
    const M5OffloadWindowStats w = b.last_window();
    bool zero                    = true;
    for (const std::int32_t t : {1, 3}) {
        for (std::int32_t h = 0; h < kHidden; ++h) {
            zero = zero && out[0][static_cast<std::size_t>(t) * kHidden + h] == 0.0F;
        }
    }
    std::printf("  unrouted columns: tokens %d accesses %lld\n", w.tokens,
                static_cast<long long>(w.accesses));
    check(zero, "unrouted columns: partial is zero");
    check(w.accesses == 2 * kTopK, "unrouted columns: only routed columns are accessed");
    check(w.tokens == 2, "unrouted columns: the policy counts routed columns as tokens");
}

} // namespace

// The prompt ring the startup planner counts (startup.cpp) is the one the runtime lends: half a
// layer of experts per GPU at tp 2 (o-prefill: the 1-GPU count halved FP4-Local's prompt chunk).
void test_ring_layers() {
    const auto uniform = [](std::int32_t K, std::size_t layers = 48) {
        return std::vector<std::int32_t>(layers, K);
    };
    check(M5OffloadExperts::ring_slots_for(576, 2) == 288, "tp 2 ring is half");
    check(M5OffloadExperts::ring_layers(576, uniform(59), 48, 2) == 5,
          "tp 2 ring layers at 59 slots");
    check(M5OffloadExperts::ring_layers(576, uniform(61), 48, 1) == 10,
          "tp 1 ring layers at 61 slots");
    check(M5OffloadExperts::ring_layers(512, uniform(64), 48, 1) == 8, "exact layers");
    check(M5OffloadExperts::layers_below(uniform(10), 5, 51) == 6,
          "layers_below: end + 1 when the layers below do not hold the slots");
    // A ring wider than every Text layer (ring_layers = text_layers + 1) leaves the workspace an
    // `end` of -1: nothing below, no read outside the profile.
    check(M5OffloadExperts::ring_layers(512, uniform(24, 4), 4, 1) == 5,
          "ring_layers: text_layers + 1 when the Text layers cannot hold the ring");
    check(M5OffloadExperts::layers_below(uniform(24, 4), -1, 1) == 1 &&
              M5OffloadExperts::layers_below(uniform(24, 4), 0, 1) == 1,
          "layers_below: an end <= 0 holds nothing");
    check(M5OffloadExperts::may_lend(uniform(66), 48, 36, 2) &&
              !M5OffloadExperts::may_lend(uniform(66), 48, 37, 2),
          "uniform layers, tp 2: at most 36 of 48 lent");
    check(M5OffloadExperts::may_lend(uniform(66), 48, 43, 1) &&
              !M5OffloadExperts::may_lend(uniform(66), 48, 44, 1),
          "uniform layers, one GPU: at most 43 of 48 lent (0.9)");
}

// The prefill ring in elastic columns and the workspace the planner and the backend size with it,
// at the one-GPU Flash-Next pool of the largest context (49 cache layers of 38 base slots + 36
// elastic columns): next to a ring in the last Text layers a prompt lends an 8192-column
// workspace (920 lend-plane slots) and not the 16384-column one (1712); with the ring in the
// columns the latter fits in the Text layers, the 32768-column one (3383) does not.
void test_column_ring() {
    using E = M5OffloadExperts;
    check(E::ring_columns(576, 49, 36) == 23 && E::ring_columns(576, 49, 23) == 23,
          "ring columns: two layers of experts plus the margin");
    check(E::ring_columns(576, 49, 22) == 22 && E::ring_columns(576, 49, 11) == 11,
          "ring columns: the backed columns when the KV left fewer");
    check(E::ring_columns(576, 49, 10) == 0 && E::ring_columns(576, 49, 0) == 0,
          "ring columns: none when they do not hold one layer of experts");
    check(E::ring_columns(512, 48, 36) == 22 && E::ring_columns(576, 0, 36) == 0,
          "ring columns: no margin, no layers");
    const std::vector<std::int32_t> base(49, 38);
    const std::int32_t ring = E::ring_layers(576, base, 48, 1);
    check(ring == 16, "one GPU: the ring lends 16 layers of 38 slots");
    check(E::workspace_layers(base, 48, ring, 920, 1, false) == 25,
          "ring in layers: the 8192-column workspace lends 25 more");
    check(E::workspace_layers(base, 48, ring, 1712, 1, false) == 0,
          "ring in layers: no 16384-column workspace");
    check(E::workspace_layers(base, 48, ring, 1712, 1, true) == 46 &&
              E::workspace_layers(base, 48, ring, 920, 1, true) == 25,
          "ring in columns: the workspace takes the last Text layers");
    check(E::workspace_layers(base, 48, ring, 48 * 38, 1, true) == 48 &&
              E::workspace_layers(base, 48, ring, 48 * 38 + 1, 1, true) == 0 &&
              E::workspace_layers(base, 48, ring, 3383, 1, true) == 0,
          "ring in columns: at most every Text layer (never the MTP layer)");
    check(E::workspace_layers(base, 48, ring, 0, 1, true) == 0, "no workspace, no layers");
    // tp 2 keeps the ring in the layers: the planner's and the backend's former rule.
    const auto b = E::layer_slot_profile(49, 48, 66, 21, 2, 0);
    check(E::workspace_layers(b, 48, E::ring_layers(576, b, 48, 2), 24 * 66, 2, false) == 24,
          "tp 2 (uniform base slots off the M5 curves): the ring in 5 layers, the workspace in 24");
}

// The per-layer slot profile keeps the pool (layers * slots_per_layer base slots) and stays within
// a partition's experts next to the elastic columns; at tp 2 with the 28 Text layers (with or
// without the MTP layer) it follows the slot demand curves (m5_slot_curves.h), elsewhere it is
// uniform.
void test_slot_profile() {
    using E = M5OffloadExperts;
    for (const std::int32_t layers : {28, 29}) {
        for (const std::int32_t K : {10, 59, 66, 120, 200}) {
            const auto b     = E::layer_slot_profile(layers, 28, K, 21, 2, 0);
            std::int64_t sum = 0;
            bool bounded     = b.size() == static_cast<std::size_t>(layers);
            for (const std::int32_t x : b) {
                sum += x;
                bounded = bounded && x >= 1 && x + 21 <= 256;
            }
            check(sum == static_cast<std::int64_t>(layers) * K && bounded,
                  "profile: layers * K base slots, each within the partition");
        }
    }
    // Pinned against `tools/m5_slot_curves.py profile 96 0` and `profile 64 16` (the same
    // allocation from the same curves).
    const auto b = E::layer_slot_profile(29, 28, 96, 0, 2, 0);
    check(b[0] == 228 && b[1] == 232 && b[6] == 81 && b[15] == 40 && b[27] == 79 && b[28] == 152,
          "profile at 96 slots: the curve allocation");
    const auto b64 = E::layer_slot_profile(29, 28, 64, 16, 2, 0);
    check(b64[0] == 204 && b64[9] == 32 && b64[15] == 20 && b64[28] == 96,
          "profile at 64 slots + 16 elastic columns: the curve allocation");
    // A larger pool gives every layer at least the slots it had (the greedy sequence continues).
    bool grows = true;
    for (std::int32_t K = 20; K <= 200; K += 4) {
        const auto lo = E::layer_slot_profile(29, 28, K, 0, 2, 0);
        const auto hi = E::layer_slot_profile(29, 28, K + 4, 0, 2, 0);
        for (std::size_t l = 0; l < lo.size(); ++l) { grows = grows && hi[l] >= lo[l]; }
    }
    check(grows, "profile: more slots never take a layer's slots away");
    check(E::layer_slot_profile(29, 28, 66, 21, 1, 0) == std::vector<std::int32_t>(29, 66),
          "profile: tp 1 stays uniform");
    check(E::layer_slot_profile(41, 40, 66, 21, 2, 0) == std::vector<std::int32_t>(41, 66),
          "profile: other layer counts stay uniform");
    // The tp 2 prefill ring fits the lendable Text layers.
    const std::int32_t ring = E::ring_layers(576, b, 28, 2);
    check(ring == 5 && E::may_lend(b, 28, ring, 2), "profile: the ring lendable at 96 slots");
}

// The resident backend computes the oracle's bits: every expert of the GPU's partition copied once
// into its pool, each rank's partial holding its partition (the two ranks' sum is the call).
void resident(Fixture& f) {
    const auto& g = ops::kMoeM5Nano;
    for (const std::int32_t ranks : {1, 2}) {
        std::vector<std::vector<float>> parts;
        const std::vector<Call> calls = {make_call(0, 3, 0, kResidentSet, 81),
                                         make_call(1, kPrompt, kMissFirst, kMissCount, 82),
                                         make_call(0, 70, 0, kResidentSet, 83)};
        std::vector<std::vector<std::vector<float>>> by_rank;
        for (std::int32_t rank = 0; rank < ranks; ++rank) {
            const auto bytes = M5ResidentExperts::pool_plane_bytes(g, kLayers, ranks);
            std::vector<void*> owned;
            const auto alloc = [&](std::size_t n) {
                void* p = nullptr;
                CUDA_CHECK(cudaMalloc(&p, n));
                owned.push_back(p);
                return p;
            };
            M5ResidentExperts::DeviceMemory m;
            for (std::size_t q = 0; q < 4; ++q) {
                m.pool[q] = static_cast<std::byte*>(alloc(static_cast<std::size_t>(bytes[q])));
            }
            m.table = Tensor(alloc(sizeof(std::int32_t) * kExperts), DType::I32, {kExperts});
            M5ResidentExperts backend(g, f.views, m, rank, ranks, f.stream);
            std::vector<std::vector<float>> outs;
            for (std::size_t i = 0; i < calls.size(); ++i) {
                outs.push_back(f.call(backend, calls[i], 900 + i));
            }
            CUDA_CHECK(cudaStreamSynchronize(f.stream));
            for (void* p : owned) { CUDA_CHECK(cudaFree(p)); }
            by_rank.push_back(std::move(outs));
        }
        bool same    = true;
        double worst = 0.0;
        for (std::size_t i = 0; i < calls.size(); ++i) {
            const auto ref = f.mapped(calls[i], 900 + i);
            const auto T   = static_cast<std::int32_t>(calls[i].columns.size());
            if (ranks == 1) {
                for (std::int32_t t = 0; t < T; ++t) {
                    same = same && column_equal(by_rank[0][i], ref, t);
                }
            } else {
                std::vector<float> sum(ref.size());
                for (std::size_t k = 0; k < sum.size(); ++k) {
                    sum[k] = by_rank[0][i][k] + by_rank[1][i][k];
                }
                for (std::int32_t t = 0; t < T; ++t) {
                    worst = std::max(worst, column_distance(sum, ref, t));
                }
            }
        }
        if (ranks == 1) {
            std::printf("  resident, one GPU: bit-exact against the oracle %d\n", same ? 1 : 0);
            check(same, "resident: one GPU gives the oracle's bits");
        } else {
            // The two partitions' partials add in another order than the oracle's one sum.
            std::printf("  resident, two partitions: worst column distance of the sum %.2e\n",
                        worst);
            check(worst < 1e-6, "resident: the two partitions sum to the call");
        }
    }
}

int main() {
    test_ring_layers();
    test_column_ring();
    test_slot_profile();
    int count             = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    if (!ops::host::host_relu2_isa_supported(ops::host::HostRelu2Isa::Avx2)) {
        std::cout << "SKIP: the host expert executor needs AVX2 + FMA\n";
        return 77;
    }
    try {
        CUDA_CHECK(cudaSetDevice(0));
        Fixture f;
        const std::vector<std::pair<const char*, std::function<void(Fixture&)>>> cases = {
            {"lifecycle", lifecycle},
            {"fills, hits, misses", fills_hits_misses},
            {"prompt keeps the residency", prompt_keeps_residency},
            {"prompt of a new conversation", prompt_new_conversation},
            {"executor failure", executor_failure},
            {"MTP routing log", mtp_routing_log},
            {"MTP trace", mtp_trace},
            {"unrouted columns", unrouted_columns},
            {"resident", resident},
        };
        for (const auto& [name, body] : cases) {
            std::printf("%s:\n", name);
            try {
                body(f);
            } catch (const std::exception& e) {
                std::cerr << "FAIL: " << name << ": " << e.what() << '\n';
                ++failures;
            }
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::printf("m5 experts: all checks passed\n");
    return 0;
}
