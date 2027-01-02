// Two-device qualification of allreduce_sum_f32 (include/ninfer/ops/allreduce.h): FP32 partials
// summed across the ranks and rounded to BF16 once, the exchange of the Qwen4Exp MoE partials.
//
// Oracle: exact. The Op's arithmetic is defined bit for bit: sum = fl32(a + b), one IEEE
// round-to-nearest-even FP32 addition, and bf16 = RNE(sum). The host evaluates both with its own
// IEEE float addition and the test's RNE encoder, so every FP32 and BF16 output bit is compared.
// Both ranks must hold the same bits (the addition is commutative).
//
// Transports: the staged path eagerly and captured, the mailbox captured (replayed with fresh
// inputs, back-to-back launches without host steps), FP32 payloads (with and without the BF16
// output) interleaved with BF16 exchanges so that one mailbox slot carries both in one capture, and
// node counts proving which transport each capture selected.
//
// --bench: per-exchange cost, inside a graph of 96 exchanges, of the BF16 payload [2560,T] (the
// attention/GDN output all-reduce) and the FP32 payload [2560,T] (the MoE partials) at T = 1, 2,
// 4, 8 on a mailbox whose slot fits the FP32 payload (the Program's sizing). Informative.
#include "core/settled_copy.h"
#include "ninfer/ops/allreduce.h"
#include "ninfer/ops/peer_mailbox.h"
#include "ninfer/ops/residual_add.h"
#include "ops/op_tester.h"
#include "ops/split_test_support.h"

#include "core/decode_graph.h"
#include "core/device.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

// Link-time wrappers (only this test executable): the Q3 held-transfer fixture intercepts the
// first packed transfer and the rank-specific retirement bypass negative control gates only the
// cuts it chooses. Everything else delegates to the real CUDA entry points.
extern "C" {
cudaError_t __real_cudaMemcpyAsync(void* dst, const void* src, std::size_t count,
                                   cudaMemcpyKind kind, cudaStream_t stream);
cudaError_t __real_cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags);
}

namespace {

struct GateHoldState {
    std::atomic<bool> release{false};
    std::atomic<bool> running{false};
    std::atomic<bool> expired{false};
    std::chrono::steady_clock::time_point deadline{};
};

GateHoldState g_gate_hold;

void CUDART_CB gate_hold_callback(void*) {
    g_gate_hold.running.store(true, std::memory_order_release);
    for (;;) {
        if (g_gate_hold.release.load(std::memory_order_acquire)) { break; }
        if (std::chrono::steady_clock::now() >= g_gate_hold.deadline) {
            g_gate_hold.expired.store(true, std::memory_order_release);
            break;
        }
    }
    g_gate_hold.running.store(false, std::memory_order_release);
}

struct TransferInterceptState {
    std::atomic<bool> active{false};
    std::atomic<bool> intercepted{false};
    std::atomic<bool> prepended_wait{false};
    const void* source     = nullptr;
    cudaMemcpyKind kind    = cudaMemcpyDefault;
    cudaEvent_t gate_event = nullptr;
};

TransferInterceptState g_transfer_intercept;

struct AbandonBypassState {
    std::atomic<bool> active{false};
    cudaStream_t bypass_stream = nullptr;
    std::atomic<int> bypassed{0};
};

AbandonBypassState g_abandon_bypass;

} // namespace

extern "C" {
cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, std::size_t count,
                                   cudaMemcpyKind kind, cudaStream_t stream) {
    TransferInterceptState& state = g_transfer_intercept;
    if (state.active.load(std::memory_order_acquire) && kind == state.kind && src == state.source &&
        !state.intercepted.exchange(true)) {
        const cudaError_t wait = __real_cudaStreamWaitEvent(stream, state.gate_event, 0);
        if (wait != cudaSuccess) {
            state.intercepted.store(false);
            return wait;
        }
        state.prepended_wait.store(true, std::memory_order_release);
    }
    return __real_cudaMemcpyAsync(dst, src, count, kind, stream);
}

cudaError_t __wrap_cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags) {
    AbandonBypassState& state = g_abandon_bypass;
    if (state.active.load(std::memory_order_acquire) && stream == state.bypass_stream) {
        state.bypassed.fetch_add(1);
        return cudaSuccess;
    }
    return __real_cudaStreamWaitEvent(stream, event, flags);
}
} // extern "C"

namespace {

constexpr std::int32_t kHidden = 2560;

std::vector<std::uint32_t> f32_bits(const std::vector<float>& values) {
    std::vector<std::uint32_t> bits(values.size());
    std::memcpy(bits.data(), values.data(), values.size() * sizeof(float));
    return bits;
}

// Partials of a realistic spread: most elements O(1), some tiny and some large, and exact
// cancellations, so the FP32 sum and the BF16 rounding see every regime.
std::vector<float> make_partial(std::size_t count, std::uint32_t seed) {
    std::vector<float> values(count);
    fill_uniform(values, seed, -4.0F, 4.0F);
    for (std::size_t i = 0; i < count; i += 7) { values[i] *= 1.0e-5F; }
    for (std::size_t i = 3; i < count; i += 11) { values[i] *= 3.0e3F; }
    return values;
}

struct Expected {
    std::vector<std::uint32_t> sum;
    std::vector<std::uint16_t> bf16;
};

Expected oracle(const std::vector<float>& a, const std::vector<float>& b, double scale) {
    Expected out;
    std::vector<float> sum(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        // One IEEE float addition (x86-64 SSE, round to nearest even), then an exact power of two.
        const volatile float s = a[i] + b[i];
        sum[i]                 = static_cast<float>(static_cast<double>(s) * scale);
    }
    out.sum = f32_bits(sum);
    out.bf16.resize(sum.size());
    for (std::size_t i = 0; i < sum.size(); ++i) { out.bf16[i] = f32_to_bf16(sum[i]); }
    return out;
}

void capture_two_devices(const ExecutionContext& ec, const DecodeGraphPeerBridge& bridge,
                         DecodeGraphDefinition& definition, const std::function<void()>& body) {
    set_device(ec, 0);
    definition.capture(
        ec.dev[0]->stream,
        [&] {
            body();
            set_device(ec, 0);
        },
        DecodeGraphPeerCapture{.bridge = &bridge, .stream = ec.dev[1]->stream});
}

void launch_two_devices(const ExecutionContext& ec, DecodeGraphExecutable& executable) {
    set_device(ec, 0);
    executable.launch(ec.dev[0]->stream);
    synchronize_both(ec);
}

// Per-rank buffers of one case.
struct RankBuffers {
    std::array<std::unique_ptr<GuardedDeviceBuffer>, 2> partial, staging, out;
    std::array<Tensor, 2> partial_t, staging_t, out_t;

    RankBuffers(const ExecutionContext& ec, std::int32_t ne0, std::int32_t ne1) {
        const std::size_t count = static_cast<std::size_t>(ne0) * static_cast<std::size_t>(ne1);
        for (int rank = 0; rank < 2; ++rank) {
            set_device(ec, rank);
            partial[rank] = std::make_unique<GuardedDeviceBuffer>(count * 4);
            staging[rank] = std::make_unique<GuardedDeviceBuffer>(count * 4);
            out[rank]     = std::make_unique<GuardedDeviceBuffer>(count * 2);
            staging[rank]->fill(0);
            out[rank]->fill(0xff);
            partial_t[rank] = Tensor(partial[rank]->data(), DType::FP32, {ne0, ne1});
            staging_t[rank] = Tensor(staging[rank]->data(), DType::FP32, {ne0, ne1});
            out_t[rank]     = Tensor(out[rank]->data(), DType::BF16, {ne0, ne1});
        }
    }

    void upload(const ExecutionContext& ec, const std::vector<float>& a,
                const std::vector<float>& b) {
        set_device(ec, 0);
        partial[0]->copy_from_host(a.data(), a.size() * 4);
        set_device(ec, 1);
        partial[1]->copy_from_host(b.data(), b.size() * 4);
        retire_staging(ec);
    }

    int verify(const ExecutionContext& ec, const std::string& label, const Expected& expected,
               bool with_out) {
        int failures            = 0;
        const std::size_t count = expected.sum.size();
        for (int rank = 0; rank < 2; ++rank) {
            set_device(ec, rank);
            const std::string rank_label = label + " rank " + std::to_string(rank);
            failures += verify_exact((rank_label + " fp32 sum").c_str(),
                                     from_device<std::uint32_t>(partial[rank]->data(), count),
                                     expected.sum);
            if (with_out) {
                failures += verify_exact((rank_label + " bf16 out").c_str(),
                                         from_device<std::uint16_t>(out[rank]->data(), count),
                                         expected.bf16);
            }
            failures += partial[rank]->verify_guards(rank_label + " partial");
            failures += staging[rank]->verify_guards(rank_label + " staging");
            failures += out[rank]->verify_guards(rank_label + " out");
        }
        return failures;
    }
};

int run_eager_case(const char* label, std::int32_t ne0, std::int32_t ne1, std::uint32_t seed,
                   bool with_out, const ExecutionContext& ec, const ops::PeerEvents& events) {
    const std::size_t count = static_cast<std::size_t>(ne0) * static_cast<std::size_t>(ne1);
    const auto a            = make_partial(count, seed);
    const auto b            = make_partial(count, seed + 1);
    RankBuffers buffers(ec, ne0, ne1);
    buffers.upload(ec, a, b);
    ops::allreduce_sum_f32(buffers.partial_t, buffers.staging_t,
                           with_out ? &buffers.out_t : nullptr, ec, events);
    synchronize_both(ec);
    return buffers.verify(ec, label, oracle(a, b, 1.0), with_out);
}

// A HostExchange capacity: the one-call buffer and lanes 0 and 1.
ops::HostExchange::Capacity exchange_capacity(std::size_t call_bytes, std::size_t lane_bytes = 0) {
    ops::HostExchange::Capacity capacity;
    capacity.call_bytes    = call_bytes;
    capacity.lane_bytes[0] = lane_bytes;
    capacity.lane_bytes[1] = lane_bytes;
    return capacity;
}

// The page-locked capacity is fixed at construction: a one-call exchange, a copy or a lane wider
// than it throws std::logic_error (leaving no lane open), and the exchange keeps working within it.
int run_capacity_case(const ExecutionContext& ec, ops::HostExchange& exchange,
                      const ops::PeerEvents& events, std::int32_t ne0, std::int32_t fitting) {
    int failures = 0;
    if (exchange.capacity() != static_cast<std::size_t>(ne0) * fitting * 4) {
        std::cerr << "host exchange capacity: " << exchange.capacity() << " bytes, not the "
                  << static_cast<std::size_t>(ne0) * fitting * 4 << " given\n";
        ++failures;
    }
    const auto refused = [&](const char* what, const std::function<void()>& call) {
        try {
            call();
            std::cerr << "host exchange capacity: " << what << " past the capacity was accepted\n";
            ++failures;
        } catch (const std::logic_error&) {}
    };
    RankBuffers wide(ec, ne0, fitting + 1);
    refused("a one-call fp32 sum",
            [&] { ops::allreduce_sum_f32(wide.partial_t, wide.staging_t, nullptr, ec, events); });
    refused("a copy", [&] {
        exchange.copy(0, wide.partial[0]->data(), wide.staging[1]->data(),
                      static_cast<std::size_t>(ne0) * (fitting + 1) * 4, ec, events);
    });
    std::array<Tensor, 2> lane_buffer, lane_staging;
    for (int rank = 0; rank < 2; ++rank) {
        lane_buffer[rank]  = Tensor(wide.out[rank]->data(), DType::BF16, {ne0, fitting + 1});
        lane_staging[rank] = Tensor(wide.staging[rank]->data(), DType::BF16, {ne0, fitting + 1});
    }
    refused("a lane", [&] { exchange.sum_begin(1, lane_buffer, lane_staging, ec); });
    refused("an unsized lane", [&] { exchange.sum_begin(2, lane_buffer, lane_staging, ec); });
    if (exchange.sum_open(1) || exchange.sum_open(2)) {
        std::cerr << "host exchange capacity: a refused lane was left open\n";
        ++failures;
    }
    synchronize_both(ec);
    failures += run_eager_case("host exchange within its capacity after refusals", ne0, fitting,
                               251u, true, ec, events);
    return failures;
}

// `sites` exchanges of the same buffers in one two-device graph, replayed with fresh inputs: the
// first site leaves s = fl(a + b), every later one doubles it exactly. A captured memset on rank 1
// skews the ranks so a stale publication would be combined (see test_allreduce.cpp). The mailbox's
// exchange count proves the transport; a mailbox capture also holds one kernel node per device
// per exchange.
int run_captured_case(const char* label, std::int32_t ne0, std::int32_t ne1, int sites,
                      bool expect_mailbox, const ExecutionContext& ec,
                      const ops::PeerEvents& events, const ops::PeerMailbox* mailbox) {
    constexpr int kReplays           = 4;
    constexpr int kBackToBack        = 3;
    constexpr std::size_t kSkewBytes = 64u << 20;
    const std::size_t count = static_cast<std::size_t>(ne0) * static_cast<std::size_t>(ne1);
    RankBuffers buffers(ec, ne0, ne1);
    set_device(ec, 1);
    DeviceBuffer skew(kSkewBytes);
    retire_staging(ec);

    const DecodeGraphPeerBridge bridge(ec.dev[0]->device, ec.dev[1]->device);
    DecodeGraphDefinition definition;
    const std::uint64_t before = mailbox != nullptr ? mailbox->captured_exchanges() : 0;
    capture_two_devices(ec, bridge, definition, [&] {
        set_device(ec, 1);
        cuda_check(cudaMemsetAsync(skew.p, 0, skew.bytes, ec.dev[1]->stream), "skew memset");
        for (int site = 0; site < sites; ++site) {
            ops::allreduce_sum_f32(buffers.partial_t, buffers.staging_t, &buffers.out_t, ec,
                                   events);
        }
    });
    int failures              = 0;
    const std::uint64_t taken = mailbox != nullptr ? mailbox->captured_exchanges() - before : 0;
    const std::size_t nodes   = definition.node_count();
    if (taken != (expect_mailbox ? static_cast<std::uint64_t>(sites) : 0)) {
        std::cerr << label << ": " << taken << " of " << sites << " sites took the mailbox, "
                  << "expected the " << (expect_mailbox ? "mailbox" : "staged") << " transport\n";
        ++failures;
    } else if (expect_mailbox && nodes != 1 + 2 * static_cast<std::size_t>(sites)) {
        std::cerr << label << ": " << nodes << " graph nodes, not one kernel node per device per "
                  << "mailbox exchange\n";
        ++failures;
    }
    DecodeGraphExecutable executable;
    executable.instantiate(definition);
    const double scale = std::ldexp(1.0, sites - 1);
    std::vector<float> a, b;
    for (int replay = 0; replay < kReplays; ++replay) {
        a = make_partial(count, 701u + 2u * static_cast<std::uint32_t>(replay));
        b = make_partial(count, 702u + 2u * static_cast<std::uint32_t>(replay));
        buffers.upload(ec, a, b);
        launch_two_devices(ec, executable);
        failures += buffers.verify(ec, std::string(label) + " replay " + std::to_string(replay),
                                   oracle(a, b, scale), true);
    }
    set_device(ec, 0);
    for (int launch = 0; launch < kBackToBack; ++launch) { executable.launch(ec.dev[0]->stream); }
    synchronize_both(ec);
    failures += buffers.verify(ec, std::string(label) + " back-to-back",
                               oracle(a, b, scale * std::ldexp(1.0, kBackToBack * sites)), true);
    if (mailbox != nullptr && mailbox->hang_reported()) {
        std::cerr << label << ": a mailbox exchange reported a hang\n";
        ++failures;
    }
    return failures;
}

// The Qwen4Exp block's exchanges on one mailbox, in one graph: per site a BF16 all-reduce
// (attention or GDN output), an FP32 one with its BF16 output (MoE partials) and an FP32 one
// without (bf16_out == nullptr). Three exchanges per site on the two-slot round robin, so each slot
// carries BF16 and FP32 payloads (different lane counts) within the capture whatever slot the
// round robin starts at. Replayed with fresh inputs: both ranks' FP32 sums and BF16 outputs against
// the exact oracle (every FP32 exchange after the first doubles the sum exactly), the BF16 buffers
// of both ranks against the same graph on the staged path; the mailbox's exchange count proves
// each transport, and the mailbox graph holds one kernel node per device per exchange.
int run_interleaved_case(const ExecutionContext& ec, const ops::PeerEvents& staged,
                         const ops::PeerEvents& mailbox_events, const ops::PeerMailbox& mailbox) {
    constexpr std::int32_t kTokens = 4;
    constexpr int kSites           = 2;
    constexpr int kReplays         = 3;
    const std::size_t count        = static_cast<std::size_t>(kHidden) * kTokens;
    // The last FP32 exchange leaves (a + b) * 2^(2 kSites - 1); the last one with a BF16 output
    // wrote the rounding of (a + b) * 2^(2 kSites - 2).
    const double sum_scale = std::ldexp(1.0, 2 * kSites - 1);
    const double out_scale = std::ldexp(1.0, 2 * kSites - 2);
    const auto run = [&](const ops::PeerEvents& events, const char* transport, std::size_t& nodes,
                         std::uint64_t& taken, int& failures) {
        RankBuffers moe(ec, kHidden, kTokens);
        std::array<std::unique_ptr<GuardedDeviceBuffer>, 2> attention, attention_staging;
        std::array<Tensor, 2> attention_t, attention_staging_t;
        for (int rank = 0; rank < 2; ++rank) {
            set_device(ec, rank);
            attention[rank]         = std::make_unique<GuardedDeviceBuffer>(count * 2);
            attention_staging[rank] = std::make_unique<GuardedDeviceBuffer>(count * 2);
            attention_staging[rank]->fill(0);
            attention_t[rank] = Tensor(attention[rank]->data(), DType::BF16, {kHidden, kTokens});
            attention_staging_t[rank] =
                Tensor(attention_staging[rank]->data(), DType::BF16, {kHidden, kTokens});
        }
        const DecodeGraphPeerBridge bridge(ec.dev[0]->device, ec.dev[1]->device);
        DecodeGraphDefinition definition;
        const std::uint64_t before = mailbox.captured_exchanges();
        capture_two_devices(ec, bridge, definition, [&] {
            for (int site = 0; site < kSites; ++site) {
                ops::allreduce_sum(attention_t, attention_staging_t, ec, events);
                ops::allreduce_sum_f32(moe.partial_t, moe.staging_t, &moe.out_t, ec, events);
                ops::allreduce_sum_f32(moe.partial_t, moe.staging_t, nullptr, ec, events);
            }
        });
        taken = mailbox.captured_exchanges() - before;
        nodes = definition.node_count();
        DecodeGraphExecutable executable;
        executable.instantiate(definition);
        std::vector<std::vector<std::uint16_t>> attention_out;
        for (int replay = 0; replay < kReplays; ++replay) {
            const auto seed = 821u + 4u * static_cast<std::uint32_t>(replay);
            for (int rank = 0; rank < 2; ++rank) {
                set_device(ec, rank);
                std::vector<float> values(count);
                fill_uniform(values, seed + 2u + static_cast<std::uint32_t>(rank), -4.0F, 4.0F);
                std::vector<std::uint16_t> bits(count);
                for (std::size_t i = 0; i < count; ++i) { bits[i] = f32_to_bf16(values[i]); }
                attention[rank]->copy_from_host(bits.data(), count * 2);
            }
            const auto a = make_partial(count, seed);
            const auto b = make_partial(count, seed + 1u);
            moe.upload(ec, a, b);
            launch_two_devices(ec, executable);
            Expected expected = oracle(a, b, sum_scale);
            expected.bf16     = oracle(a, b, out_scale).bf16;
            failures += moe.verify(
                ec, std::string("interleaved ") + transport + " replay " + std::to_string(replay),
                expected, true);
            for (int rank = 0; rank < 2; ++rank) {
                set_device(ec, rank);
                attention_out.push_back(from_device<std::uint16_t>(attention[rank]->data(), count));
                failures += attention[rank]->verify_guards(std::string("interleaved attention ") +
                                                           transport);
            }
        }
        return attention_out;
    };
    int failures              = 0;
    std::size_t mailbox_nodes = 0, staged_nodes = 0;
    std::uint64_t mailbox_taken = 0, staged_taken = 0;
    const auto via_mailbox = run(mailbox_events, "mailbox", mailbox_nodes, mailbox_taken, failures);
    const auto via_staged  = run(staged, "staged", staged_nodes, staged_taken, failures);
    if (mailbox_taken != 3 * kSites || mailbox_nodes != 2 * 3 * kSites) {
        std::cerr << "interleaved: " << mailbox_taken << " mailbox exchanges in " << mailbox_nodes
                  << " graph nodes, expected " << 3 * kSites << " in " << 2 * 3 * kSites << '\n';
        ++failures;
    }
    for (std::size_t i = 0; i < via_mailbox.size(); ++i) {
        const std::string label = "interleaved bf16 all-reduce replay " + std::to_string(i / 2) +
                                  " rank " + std::to_string(i % 2) + " equals staged";
        failures += verify_exact(label.c_str(), via_mailbox[i], via_staged[i]);
    }
    if (mailbox.hang_reported()) {
        std::cerr << "interleaved: a mailbox exchange reported a hang\n";
        ++failures;
    }
    return failures;
}

// allreduce_sum_pair(): a BF16 [rows,T] and an FP32 [latent,T] all-reduce, several sites in one
// graph with a BF16 exchange between them so that a slot carries both kinds, replayed with fresh
// inputs; every buffer of both ranks against the two calls on the staged path. A captured memset
// skews the ranks. `shared`: whether the pair fits the mailbox's slot and takes one exchange.
// `hint_ranges` > 0: every pair also prefetches that many ranges (PeerMailbox::set_l2_prefetch).
int run_pair_case(const char* label, std::int32_t rows, std::int32_t latent, std::int32_t tokens,
                  bool shared, int hint_ranges, const ExecutionContext& ec,
                  const ops::PeerEvents& staged, const ops::PeerEvents& mailbox_events,
                  ops::PeerMailbox& mailbox) {
    constexpr int kSites             = 3;
    constexpr int kReplays           = 4;
    constexpr std::size_t kHintBytes = 1u << 20;
    constexpr std::size_t kSkewBytes = 64u << 20;
    const std::size_t wide   = static_cast<std::size_t>(rows) * static_cast<std::size_t>(tokens);
    const std::size_t narrow = static_cast<std::size_t>(latent) * static_cast<std::size_t>(tokens);
    int failures             = 0;
    std::uint64_t taken      = 0;
    const auto run           = [&](const ops::PeerEvents& events, bool pair) {
        std::array<std::unique_ptr<GuardedDeviceBuffer>, 2> x, x_staging, partial, partial_staging;
        std::array<Tensor, 2> x_t, x_staging_t, partial_t, partial_staging_t;
        for (int rank = 0; rank < 2; ++rank) {
            set_device(ec, rank);
            x[rank]               = std::make_unique<GuardedDeviceBuffer>(wide * 2);
            x_staging[rank]       = std::make_unique<GuardedDeviceBuffer>(wide * 2);
            partial[rank]         = std::make_unique<GuardedDeviceBuffer>(narrow * 4);
            partial_staging[rank] = std::make_unique<GuardedDeviceBuffer>(narrow * 4);
            x_t[rank]             = Tensor(x[rank]->data(), DType::BF16, {rows, tokens});
            x_staging_t[rank]     = Tensor(x_staging[rank]->data(), DType::BF16, {rows, tokens});
            partial_t[rank]       = Tensor(partial[rank]->data(), DType::FP32, {latent, tokens});
            partial_staging_t[rank] =
                Tensor(partial_staging[rank]->data(), DType::FP32, {latent, tokens});
        }
        std::array<std::unique_ptr<DeviceBuffer>, 2> weights;
        for (int rank = 0; rank < 2; ++rank) {
            set_device(ec, rank);
            weights[rank] = std::make_unique<DeviceBuffer>(kHintBytes);
        }
        set_device(ec, 1);
        DeviceBuffer skew(kSkewBytes);
        const DecodeGraphPeerBridge bridge(ec.dev[0]->device, ec.dev[1]->device);
        DecodeGraphDefinition definition;
        const std::uint64_t before = mailbox.captured_exchanges();
        capture_two_devices(ec, bridge, definition, [&] {
            set_device(ec, 1);
            cuda_check(cudaMemsetAsync(skew.p, 0, skew.bytes, ec.dev[1]->stream), "skew memset");
            for (int site = 0; site < kSites; ++site) {
                if (pair) {
                    for (int rank = 0; hint_ranges > 0 && rank < 2; ++rank) {
                        const std::vector<ops::PeerL2Range> ranges(
                            static_cast<std::size_t>(hint_ranges), {weights[rank]->p, kHintBytes});
                        mailbox.set_l2_prefetch(rank, ranges);
                    }
                    ops::allreduce_sum_pair(x_t, x_staging_t, partial_t, partial_staging_t, ec,
                                                      events);
                } else {
                    ops::allreduce_sum(x_t, x_staging_t, ec, events);
                    ops::allreduce_sum_f32(partial_t, partial_staging_t, nullptr, ec, events);
                }
                if (site == 0) { ops::allreduce_sum(x_t, x_staging_t, ec, events); }
            }
        });
        taken = mailbox.captured_exchanges() - before;
        DecodeGraphExecutable executable;
        executable.instantiate(definition);
        std::vector<std::vector<std::uint32_t>> out;
        for (int replay = 0; replay < kReplays; ++replay) {
            const auto seed = 911u + 4u * static_cast<std::uint32_t>(replay);
            for (int rank = 0; rank < 2; ++rank) {
                set_device(ec, rank);
                const auto r = static_cast<std::uint32_t>(rank);
                std::vector<float> values(wide);
                fill_uniform(values, seed + 2u + r, -4.0F, 4.0F);
                std::vector<std::uint16_t> bits(wide);
                for (std::size_t i = 0; i < wide; ++i) { bits[i] = f32_to_bf16(values[i]); }
                x[rank]->copy_from_host(bits.data(), wide * 2);
                const auto part = make_partial(narrow, seed + r);
                partial[rank]->copy_from_host(part.data(), narrow * 4);
            }
            retire_staging(ec);
            launch_two_devices(ec, executable);
            for (int rank = 0; rank < 2; ++rank) {
                set_device(ec, rank);
                const auto sum = from_device<std::uint16_t>(x[rank]->data(), wide);
                out.emplace_back(sum.begin(), sum.end());
                out.push_back(from_device<std::uint32_t>(partial[rank]->data(), narrow));
                failures += x[rank]->verify_guards(std::string(label) + " bf16");
                failures += partial[rank]->verify_guards(std::string(label) + " fp32");
            }
        }
        return out;
    };
    const auto expected = run(staged, false);
    const auto actual   = run(mailbox_events, true);
    // One exchange per pair and the interleaved one; a pair past the slot may still find each of
    // its operands within it.
    const bool one_exchange = taken == kSites + 1;
    if (one_exchange != shared) {
        std::cerr << label << ": " << taken << " exchanges for " << kSites << " pairs\n";
        ++failures;
    }
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const std::string part = std::string(label) + " replay " + std::to_string(i / 4) +
                                 " rank " + std::to_string(i / 2 % 2) +
                                 (i % 2 == 0 ? " bf16" : " fp32");
        failures += verify_exact(part.c_str(), actual[i], expected[i]);
    }
    if (mailbox.hang_reported()) {
        std::cerr << label << ": a mailbox exchange reported a hang\n";
        ++failures;
    }
    return failures;
}

// The pairs of a batch on wide slots, on a mailbox sized as a Program of `kRequests` requests at
// four columns each sizes it: the ordinary slot carries one request's pair, the wide one the
// batch's. Between two pairs the case's BF16 exchange alternates with them on the wide slots, or,
// at 5 and 6 columns, fits an ordinary one alone while its pair does not. The second shape's BF16
// operand never fills its last lane, so the slots hold the rounding of every request.
int run_wide_pair_cases(const ExecutionContext& ec, const ops::PeerEvents& staged) {
    constexpr std::int32_t kRequests = 4;
    constexpr std::int32_t kColumns  = 4;
    int failures                     = 0;
    for (const auto& [rows, latent] : {std::pair{3072, 768}, std::pair{3080, 772}}) {
        const std::size_t request = ops::PeerMailbox::pair_bytes(
            static_cast<std::size_t>(rows) * kColumns * sizeof(std::uint16_t),
            static_cast<std::size_t>(latent) * kColumns * sizeof(float));
        ops::PeerMailbox mailbox(ec, request, 2, kRequests * request);
        ops::PeerEvents events(ec);
        events.attach_mailbox(&mailbox);
        const auto run = [&](std::int32_t columns, bool shared, int hint_ranges) {
            const std::string label = "wide pair [" + std::to_string(rows) + "," +
                                      std::to_string(columns) + "] + [" + std::to_string(latent) +
                                      "," + std::to_string(columns) + "], " +
                                      std::to_string(hint_ranges) + " ranges";
            failures += run_pair_case(label.c_str(), rows, latent, columns, shared, hint_ranges, ec,
                                      staged, events, mailbox);
        };
        for (const std::int32_t columns : {4, 5, 6, 8, 12, 15, 16}) { run(columns, true, 0); }
        run(16, true, 3);
        run(16, true, 6);
        run(kRequests * kColumns + 2, false, 0);
    }
    return failures;
}

// Two wide slots share no byte: rank 0 waits in one with its pair published while a whole exchange
// runs in the other, then rank 1 reads the first.
int run_wide_slots_apart(const ExecutionContext& ec) {
    constexpr std::size_t kWide   = 3072 * 16; // BF16 elements
    constexpr std::size_t kNarrow = 768 * 16;  // FP32 elements
    const std::size_t bytes       = ops::PeerMailbox::pair_bytes(kWide * 2, kNarrow * 4);
    ops::PeerMailbox mailbox(ec, bytes / 4, 2, bytes);

    struct Exchange {
        int slot = 0;
        std::array<std::unique_ptr<GuardedDeviceBuffer>, 2> bf16, fp32;
        std::vector<std::uint16_t> bf16_sum;
        std::vector<std::uint32_t> fp32_sum;
    };

    std::array<Exchange, 2> exchanges;
    for (std::size_t e = 0; e < 2; ++e) {
        Exchange& x = exchanges[e];
        x.slot      = mailbox.take_capture_slot(bytes);
        std::array<std::vector<float>, 2> wide, narrow;
        for (std::size_t r = 0; r < 2; ++r) {
            const auto seed = static_cast<std::uint32_t>(7000 + 10 * e + r);
            wide[r].resize(kWide);
            fill_uniform(wide[r], seed, -4.0F, 4.0F);
            std::vector<std::uint16_t> rounded(kWide);
            for (std::size_t i = 0; i < kWide; ++i) {
                rounded[i] = f32_to_bf16(wide[r][i]);
                wide[r][i] = bf16_to_f32(rounded[i]);
            }
            narrow[r] = make_partial(kNarrow, seed + 100);
            set_device(ec, static_cast<int>(r));
            x.bf16[r] = std::make_unique<GuardedDeviceBuffer>(kWide * 2);
            x.fp32[r] = std::make_unique<GuardedDeviceBuffer>(kNarrow * 4);
            x.bf16[r]->copy_from_host(rounded.data(), kWide * 2);
            x.fp32[r]->copy_from_host(narrow[r].data(), kNarrow * 4);
        }
        for (std::size_t i = 0; i < kWide; ++i) {
            x.bf16_sum.push_back(f32_to_bf16(wide[0][i] + wide[1][i]));
        }
        x.fp32_sum = oracle(narrow[0], narrow[1], 1.0).sum;
    }
    retire_staging(ec);

    const auto enqueue = [&](int rank, const Exchange& x, cudaStream_t stream) {
        const auto r = static_cast<std::size_t>(rank);
        set_device(ec, rank);
        mailbox.enqueue_exchange_sum_pair(rank, x.slot, x.bf16[r]->data(), kWide * 2,
                                          x.fp32[r]->data(), kNarrow * 4, stream);
    };
    const auto finish = [&](int rank, cudaStream_t stream) {
        set_device(ec, rank);
        cuda_check(cudaStreamSynchronize(stream), "wide slots apart");
    };
    set_device(ec, 0);
    cudaStream_t waiting = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&waiting, cudaStreamNonBlocking), "waiting stream");
    enqueue(0, exchanges[0], waiting);
    std::this_thread::sleep_for(std::chrono::milliseconds(50)); // its pair is in the slot
    for (int rank = 0; rank < 2; ++rank) { enqueue(rank, exchanges[1], ec.dev[rank]->stream); }
    for (int rank = 0; rank < 2; ++rank) { finish(rank, ec.dev[rank]->stream); }
    enqueue(1, exchanges[0], ec.dev[1]->stream);
    finish(1, ec.dev[1]->stream);
    finish(0, waiting);
    cuda_check(cudaStreamDestroy(waiting), "waiting stream");

    int failures = 0;
    for (const Exchange& x : exchanges) {
        for (std::size_t r = 0; r < 2; ++r) {
            set_device(ec, static_cast<int>(r));
            if (from_device<std::uint16_t>(x.bf16[r]->data(), kWide) != x.bf16_sum ||
                from_device<std::uint32_t>(x.fp32[r]->data(), kNarrow) != x.fp32_sum) {
                std::cerr << "wide slots apart: slot " << x.slot << ", rank " << r
                          << ": another exchange's data\n";
                ++failures;
            }
        }
    }
    if (mailbox.hang_reported()) {
        std::cerr << "wide slots apart: the mailbox reported a hang\n";
        ++failures;
    }
    std::cout << (failures != 0 ? "FAIL " : "OK ") << "wide slots apart\n";
    return failures;
}

int run_rejections(const ExecutionContext& ec, const ops::PeerEvents& events) {
    int failures = 0;
    RankBuffers buffers(ec, 16, 1);
    const auto expect_throw = [&](const char* what, auto&& body) {
        try {
            body();
        } catch (const std::invalid_argument&) { return; } catch (const std::exception& e) {
            std::cerr << "rejection " << what << ": wrong exception " << e.what() << '\n';
            ++failures;
            return;
        }
        std::cerr << "rejection " << what << ": accepted\n";
        ++failures;
    };
    expect_throw("bf16 partial", [&] {
        auto partial     = buffers.partial_t;
        partial[0].dtype = DType::BF16;
        ops::allreduce_sum_f32(partial, buffers.staging_t, nullptr, ec, events);
    });
    expect_throw("aliased staging", [&] {
        ops::allreduce_sum_f32(buffers.partial_t, buffers.partial_t, nullptr, ec, events);
    });
    expect_throw("fp32 output", [&] {
        auto out = buffers.out_t;
        out[1]   = buffers.staging_t[1];
        ops::allreduce_sum_f32(buffers.partial_t, buffers.staging_t, &out, ec, events);
    });
    expect_throw("shape mismatch", [&] {
        auto staging = buffers.staging_t;
        staging[1]   = Tensor(staging[1].data, DType::FP32, {8, 2});
        ops::allreduce_sum_f32(buffers.partial_t, staging, nullptr, ec, events);
    });
    return failures;
}

// Mean per-exchange time of `sites` captured all-reduces of [2560,T], median over batches.
double captured_exchange_us(const ExecutionContext& ec, const ops::PeerEvents& events,
                            std::int32_t tokens, bool fp32) {
    constexpr int kSites   = 96;
    constexpr int kWarmup  = 10;
    constexpr int kBatches = 7;
    constexpr int kReplays = 40;
    RankBuffers buffers(ec, kHidden, tokens);
    std::array<std::unique_ptr<GuardedDeviceBuffer>, 2> bf16, bf16_staging;
    std::array<Tensor, 2> bf16_t, bf16_staging_t;
    const std::size_t count = static_cast<std::size_t>(kHidden) * tokens;
    for (int rank = 0; rank < 2; ++rank) {
        set_device(ec, rank);
        bf16[rank]         = std::make_unique<GuardedDeviceBuffer>(count * 2);
        bf16_staging[rank] = std::make_unique<GuardedDeviceBuffer>(count * 2);
        bf16[rank]->fill(0);
        bf16_staging[rank]->fill(0);
        bf16_t[rank]         = Tensor(bf16[rank]->data(), DType::BF16, {kHidden, tokens});
        bf16_staging_t[rank] = Tensor(bf16_staging[rank]->data(), DType::BF16, {kHidden, tokens});
    }
    buffers.upload(ec, std::vector<float>(count, 0.0F), std::vector<float>(count, 0.0F));
    const DecodeGraphPeerBridge bridge(ec.dev[0]->device, ec.dev[1]->device);
    DecodeGraphDefinition definition;
    capture_two_devices(ec, bridge, definition, [&] {
        for (int site = 0; site < kSites; ++site) {
            if (fp32) {
                ops::allreduce_sum_f32(buffers.partial_t, buffers.staging_t, &buffers.out_t, ec,
                                       events);
            } else {
                ops::allreduce_sum(bf16_t, bf16_staging_t, ec, events);
            }
        }
    });
    DecodeGraphExecutable executable;
    executable.instantiate(definition);
    for (int i = 0; i < kWarmup; ++i) { launch_two_devices(ec, executable); }
    std::vector<double> per_exchange;
    for (int batch = 0; batch < kBatches; ++batch) {
        const auto started = std::chrono::steady_clock::now();
        set_device(ec, 0);
        for (int i = 0; i < kReplays; ++i) { executable.launch(ec.dev[0]->stream); }
        synchronize_both(ec);
        const std::chrono::duration<double, std::micro> elapsed =
            std::chrono::steady_clock::now() - started;
        per_exchange.push_back(elapsed.count() / (static_cast<double>(kReplays) * kSites));
    }
    std::sort(per_exchange.begin(), per_exchange.end());
    return per_exchange[per_exchange.size() / 2];
}

void run_bench(const ExecutionContext& ec) {
    std::cout << "bench: captured all-reduce of [2560,T], graph of 96 exchanges, median of 7 "
                 "batches of 40 replays (us per exchange)\n";
    std::cout << "  T  bf16_bytes  bf16_us  fp32_bytes  fp32_us  fp32-bf16_us\n";
    for (const std::int32_t tokens : {1, 2, 4, 8}) {
        // The Program sizes the slot for the widest exchange of the round: the FP32 partials.
        ops::PeerMailbox mailbox(ec, static_cast<std::size_t>(kHidden) * tokens * 4);
        ops::PeerEvents events(ec);
        events.attach_mailbox(&mailbox);
        const double bf16 = captured_exchange_us(ec, events, tokens, false);
        const double fp32 = captured_exchange_us(ec, events, tokens, true);
        std::printf("  %d  %10d  %7.2f  %10d  %7.2f  %+.2f\n", tokens, kHidden * tokens * 2, bf16,
                    kHidden * tokens * 4, fp32, fp32 - bf16);
        if (mailbox.hang_reported()) { std::cout << "  (mailbox hang reported)\n"; }
    }
}

// The eager HostExchange transport. `calls` back-to-back exchanges of the same buffers with no
// host step between them and a 64 MB memset skewing rank 1 before each: the first leaves
// s = fl(a + b), each later one doubles it exactly, so a host buffer overwritten before the peer
// read it (or an operand overwritten before it was copied out) breaks the bits.
int run_host_exchange_case(const char* label, std::int32_t ne0, std::int32_t ne1, int calls,
                           std::uint32_t seed, const ExecutionContext& ec,
                           const ops::PeerEvents& events) {
    const std::size_t count = static_cast<std::size_t>(ne0) * static_cast<std::size_t>(ne1);
    const auto a            = make_partial(count, seed);
    const auto b            = make_partial(count, seed + 1);
    RankBuffers buffers(ec, ne0, ne1);
    buffers.upload(ec, a, b);
    set_device(ec, 1);
    DeviceBuffer skew(64u << 20);
    synchronize_both(ec);
    for (int call = 0; call < calls; ++call) {
        set_device(ec, 1);
        cuda_check(cudaMemsetAsync(skew.p, call, skew.bytes, ec.dev[1]->stream), "skew memset");
        ops::allreduce_sum_f32(buffers.partial_t, buffers.staging_t, &buffers.out_t, ec, events);
    }
    synchronize_both(ec);
    return buffers.verify(ec, label, oracle(a, b, std::ldexp(1.0, calls - 1)), true);
}

// The split-phase FP32 sum on two lanes over the column halves [0,split) and [split,ne1), `rounds`
// times as a pass of prompt chunks issues them (begin A, begin B, finish A, begin A, ...), a 64 MB
// memset skewing rank 1 before every begin: s = fl(a + b) after a half's first call, doubled
// exactly by every later one.
int run_split_f32_case(const char* label, std::int32_t ne0, std::int32_t ne1, std::int32_t split,
                       int rounds, std::uint32_t seed, const ExecutionContext& ec,
                       const ops::PeerEvents& host) {
    const std::size_t count = static_cast<std::size_t>(ne0) * static_cast<std::size_t>(ne1);
    const auto a            = make_partial(count, seed);
    const auto b            = make_partial(count, seed + 1);
    RankBuffers buffers(ec, ne0, ne1);
    buffers.upload(ec, a, b);
    std::array<std::array<Tensor, 2>, 2> partial, staging;
    for (int rank = 0; rank < 2; ++rank) {
        partial[0][rank] = buffers.partial_t[rank].slice(1, 0, split);
        partial[1][rank] = buffers.partial_t[rank].slice(1, split, ne1 - split);
        staging[0][rank] = buffers.staging_t[rank].slice(1, 0, split);
        staging[1][rank] = buffers.staging_t[rank].slice(1, split, ne1 - split);
    }
    set_device(ec, 1);
    DeviceBuffer skew(64u << 20);
    synchronize_both(ec);
    for (int round = 0; round <= rounds; ++round) {
        for (int h = 0; h < 2; ++h) {
            if (round > 0) { ops::allreduce_sum_f32_finish(partial[h], staging[h], ec, host, h); }
            if (round == rounds) { continue; }
            set_device(ec, 1);
            cuda_check(cudaMemsetAsync(skew.p, round * 2 + h, skew.bytes, ec.dev[1]->stream),
                       "skew memset");
            ops::allreduce_sum_f32_begin(partial[h], staging[h], ec, host, h);
        }
    }
    synchronize_both(ec);
    return buffers.verify(ec, label, oracle(a, b, std::ldexp(1.0, rounds - 1)), false);
}

// allgather_halves, `calls` times back to back behind a 64 MB memset skewing rank 1: each rank
// writes its half of an I32 [ne0,ne1] buffer (the other half holds a filler), and both ranks must
// end with both halves of the last call.
int run_allgather_case(const char* label, std::int32_t ne0, std::int32_t ne1, int calls,
                       const ExecutionContext& ec, const ops::PeerEvents& events) {
    const std::size_t count = static_cast<std::size_t>(ne0) * static_cast<std::size_t>(ne1);
    std::array<std::unique_ptr<GuardedDeviceBuffer>, 2> buffer;
    std::array<Tensor, 2> tensor;
    std::vector<std::vector<std::int32_t>> value(static_cast<std::size_t>(calls));
    std::vector<std::array<std::unique_ptr<GuardedDeviceBuffer>, 2>> half(value.size());
    for (std::size_t call = 0; call < value.size(); ++call) {
        value[call].resize(count);
        for (std::size_t i = 0; i < count; ++i) {
            value[call][i] = static_cast<std::int32_t>((i * 2654435761U) ^ (call * 40503U));
        }
        for (int rank = 0; rank < 2; ++rank) {
            set_device(ec, rank);
            half[call][rank] = std::make_unique<GuardedDeviceBuffer>(count / 2 * 4);
            half[call][rank]->copy_from_host(value[call].data() + rank * (count / 2),
                                             count / 2 * 4);
        }
    }
    for (int rank = 0; rank < 2; ++rank) {
        set_device(ec, rank);
        buffer[rank] = std::make_unique<GuardedDeviceBuffer>(count * 4);
        buffer[rank]->fill(0x5a);
        tensor[rank] = Tensor(buffer[rank]->data(), DType::I32, {ne0, ne1});
    }
    set_device(ec, 1);
    DeviceBuffer skew(64u << 20);
    synchronize_both(ec);
    for (std::size_t call = 0; call < value.size(); ++call) {
        set_device(ec, 1);
        cuda_check(cudaMemsetAsync(skew.p, static_cast<int>(call), skew.bytes, ec.dev[1]->stream),
                   "skew memset");
        for (int rank = 0; rank < 2; ++rank) {
            set_device(ec, rank);
            cuda_check(cudaMemcpyAsync(static_cast<std::byte*>(buffer[rank]->data()) +
                                           rank * (count / 2 * 4),
                                       half[call][rank]->data(), count / 2 * 4,
                                       cudaMemcpyDeviceToDevice, ec.dev[rank]->stream),
                       "half copy");
        }
        ops::allgather_halves(tensor, ec, events);
    }
    synchronize_both(ec);
    int failures = 0;
    for (int rank = 0; rank < 2; ++rank) {
        set_device(ec, rank);
        const std::string rank_label = std::string(label) + " rank " + std::to_string(rank);
        failures +=
            verify_exact(rank_label.c_str(), from_device<std::int32_t>(buffer[rank]->data(), count),
                         value.back());
        failures += buffer[rank]->verify_guards(rank_label);
    }
    return failures;
}

// The BF16 allreduce_sum through the HostExchange, back to back, against the exact host oracle:
// s = RNE_bf16(x0 + x1) after the first call, doubled (exactly) by every later call. The
// driver-staged pull of the same calls is computed and reported, not counted: without peer access
// that pull is not ordered after the previous call's in-place combine on the source device and
// reads stale operands back to back (~25 % of runs), and production eager exchanges take the
// HostExchange.
int run_host_exchange_bf16_case(const char* label, std::int32_t ne0, std::int32_t ne1, int calls,
                                std::uint32_t seed, const ExecutionContext& ec,
                                const ops::PeerEvents& staged, const ops::PeerEvents& host) {
    const std::size_t count = static_cast<std::size_t>(ne0) * static_cast<std::size_t>(ne1);
    std::array<std::vector<std::uint16_t>, 2> input;
    for (int rank = 0; rank < 2; ++rank) {
        std::vector<float> v(count);
        fill_uniform(v, seed + static_cast<std::uint32_t>(rank), -2.0F, 2.0F);
        input[rank].resize(count);
        for (std::size_t i = 0; i < count; ++i) { input[rank][i] = f32_to_bf16(v[i]); }
    }
    std::array<std::array<std::vector<std::uint16_t>, 2>, 2> result;
    for (int variant = 0; variant < 2; ++variant) {
        std::array<std::unique_ptr<GuardedDeviceBuffer>, 2> buffer, staging;
        std::array<Tensor, 2> buffer_t, staging_t;
        for (int rank = 0; rank < 2; ++rank) {
            set_device(ec, rank);
            buffer[rank]  = std::make_unique<GuardedDeviceBuffer>(count * 2);
            staging[rank] = std::make_unique<GuardedDeviceBuffer>(count * 2);
            buffer[rank]->copy_from_host(input[rank].data(), count * 2);
            buffer_t[rank]  = Tensor(buffer[rank]->data(), DType::BF16, {ne0, ne1});
            staging_t[rank] = Tensor(staging[rank]->data(), DType::BF16, {ne0, ne1});
        }
        synchronize_both(ec);
        for (int call = 0; call < calls; ++call) {
            ops::allreduce_sum(buffer_t, staging_t, ec, variant == 0 ? staged : host);
        }
        synchronize_both(ec);
        for (int rank = 0; rank < 2; ++rank) {
            set_device(ec, rank);
            result[variant][rank] = from_device<std::uint16_t>(buffer[rank]->data(), count);
        }
    }
    std::vector<std::uint16_t> oracle(count);
    const auto widen = [](std::uint16_t b) {
        const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
        float v               = 0.0F;
        std::memcpy(&v, &u, sizeof(v));
        return v;
    };
    for (std::size_t i = 0; i < count; ++i) {
        const volatile float s = widen(input[0][i]) + widen(input[1][i]);
        std::uint16_t b        = f32_to_bf16(s);
        for (int call = 1; call < calls; ++call) {
            const volatile float d = widen(b) + widen(b);
            b                      = f32_to_bf16(d);
        }
        oracle[i] = b;
    }
    int failures = 0;
    for (int rank = 0; rank < 2; ++rank) {
        failures += verify_exact((std::string(label) + " rank " + std::to_string(rank)).c_str(),
                                 result[1][rank], oracle);
        std::size_t stale = 0;
        for (std::size_t i = 0; i < count; ++i) { stale += result[0][rank][i] != oracle[i]; }
        if (stale != 0) {
            std::cout << label << " rank " << rank << ": note: driver-staged pull " << stale
                      << " of " << count << " values stale back to back (not counted)\n";
        }
    }
    return failures;
}

// Prefill overlap: the split-phase BF16 sum (allreduce_sum_begin / allreduce_sum_finish) on two
// lanes over the two column halves [0,split) and [split,ne1) of one buffer, issued as the
// overlapped prefill issues them (begin A, begin B, then per round finish A, begin A, finish B,
// begin B), a 64 MB memset skewing rank 1 before every begin, then one allreduce_sum() of the
// whole buffer through the same exchange. Exact oracle: RNE_bf16(x0 + x1) after a half's first
// call, doubled exactly by every later call, so a lane finished early, a host buffer or staging
// reused before the peer read it, or an operand overwritten before it was copied out breaks the
// bits.
int run_split_lane_case(const char* label, std::int32_t ne0, std::int32_t ne1, std::int32_t split,
                        int rounds, std::uint32_t seed, const ExecutionContext& ec,
                        const ops::PeerEvents& host) {
    const std::size_t count = static_cast<std::size_t>(ne0) * static_cast<std::size_t>(ne1);
    std::array<std::vector<std::uint16_t>, 2> input;
    for (int rank = 0; rank < 2; ++rank) {
        std::vector<float> v(count);
        fill_uniform(v, seed + static_cast<std::uint32_t>(rank), -2.0F, 2.0F);
        input[rank].resize(count);
        for (std::size_t i = 0; i < count; ++i) { input[rank][i] = f32_to_bf16(v[i]); }
    }
    std::array<std::unique_ptr<GuardedDeviceBuffer>, 2> buffer, staging;
    std::array<Tensor, 2> buffer_t, staging_t;
    for (int rank = 0; rank < 2; ++rank) {
        set_device(ec, rank);
        buffer[rank]  = std::make_unique<GuardedDeviceBuffer>(count * 2);
        staging[rank] = std::make_unique<GuardedDeviceBuffer>(count * 2);
        buffer[rank]->copy_from_host(input[rank].data(), count * 2);
        buffer_t[rank]  = Tensor(buffer[rank]->data(), DType::BF16, {ne0, ne1});
        staging_t[rank] = Tensor(staging[rank]->data(), DType::BF16, {ne0, ne1});
    }
    std::array<std::array<Tensor, 2>, 2> half_buffer, half_staging;
    for (int h = 0; h < 2; ++h) {
        const std::int32_t first = h == 0 ? 0 : split;
        const std::int32_t n     = h == 0 ? split : ne1 - split;
        for (int rank = 0; rank < 2; ++rank) {
            half_buffer[h][rank]  = buffer_t[rank].slice(1, first, n);
            half_staging[h][rank] = staging_t[rank].slice(1, first, n);
        }
    }
    set_device(ec, 1);
    DeviceBuffer skew(64u << 20);
    synchronize_both(ec);
    int failures = 0;
    if (!ops::allreduce_sum_split_available(ec, host)) {
        std::cerr << label << ": split all-reduce unavailable with a host exchange\n";
        return 1;
    }
    for (int round = 0; round < rounds; ++round) {
        for (int h = 0; h < 2; ++h) {
            if (round > 0) { ops::allreduce_sum_finish(ec, host, h); }
            set_device(ec, 1);
            cuda_check(cudaMemsetAsync(skew.p, round * 2 + h, skew.bytes, ec.dev[1]->stream),
                       "skew memset");
            ops::allreduce_sum_begin(half_buffer[h], half_staging[h], ec, host, h);
        }
    }
    ops::allreduce_sum_finish(ec, host, 0);
    ops::allreduce_sum_finish(ec, host, 1);
    ops::allreduce_sum(buffer_t, staging_t, ec, host);
    synchronize_both(ec);
    std::vector<std::uint16_t> oracle(count);
    const auto widen = [](std::uint16_t b) {
        const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
        float v               = 0.0F;
        std::memcpy(&v, &u, sizeof(v));
        return v;
    };
    for (std::size_t i = 0; i < count; ++i) {
        const volatile float s = widen(input[0][i]) + widen(input[1][i]);
        std::uint16_t b        = f32_to_bf16(s);
        for (int call = 0; call < rounds; ++call) {
            const volatile float d = widen(b) + widen(b);
            b                      = f32_to_bf16(d);
        }
        oracle[i] = b;
    }
    for (int rank = 0; rank < 2; ++rank) {
        set_device(ec, rank);
        const auto result = from_device<std::uint16_t>(buffer[rank]->data(), count);
        failures += verify_exact((std::string(label) + " rank " + std::to_string(rank)).c_str(),
                                 result, oracle);
    }
    return failures;
}

// The split-phase sum closed by allreduce_sum_receive (a caller folding the combine into the Op
// that reads the sum), on two lanes over the column halves [0,split) and [split,ne1), each begun
// behind a 64 MB memset skewing rank 1: after both receives each rank's buffer still holds its
// own operand and its staging the peer's, bit for bit, both lanes are closed, and residual_add of
// the two (the folded combine) gives allreduce_sum()'s RNE_bf16(x0 + x1) on both ranks.
int run_split_receive_case(const char* label, std::int32_t ne0, std::int32_t ne1,
                           std::int32_t split, std::uint32_t seed, const ExecutionContext& ec,
                           const ops::PeerEvents& host, const ops::HostExchange& exchange) {
    const std::size_t count = static_cast<std::size_t>(ne0) * static_cast<std::size_t>(ne1);
    std::array<std::vector<std::uint16_t>, 2> input;
    for (int rank = 0; rank < 2; ++rank) {
        std::vector<float> v(count);
        fill_uniform(v, seed + static_cast<std::uint32_t>(rank), -2.0F, 2.0F);
        input[rank].resize(count);
        for (std::size_t i = 0; i < count; ++i) { input[rank][i] = f32_to_bf16(v[i]); }
    }
    std::array<std::unique_ptr<GuardedDeviceBuffer>, 2> buffer, staging;
    std::array<Tensor, 2> buffer_t, staging_t;
    for (int rank = 0; rank < 2; ++rank) {
        set_device(ec, rank);
        buffer[rank]  = std::make_unique<GuardedDeviceBuffer>(count * 2);
        staging[rank] = std::make_unique<GuardedDeviceBuffer>(count * 2);
        buffer[rank]->copy_from_host(input[rank].data(), count * 2);
        buffer_t[rank]  = Tensor(buffer[rank]->data(), DType::BF16, {ne0, ne1});
        staging_t[rank] = Tensor(staging[rank]->data(), DType::BF16, {ne0, ne1});
    }
    std::array<std::array<Tensor, 2>, 2> half_buffer, half_staging;
    for (int h = 0; h < 2; ++h) {
        const std::int32_t first = h == 0 ? 0 : split;
        const std::int32_t n     = h == 0 ? split : ne1 - split;
        for (int rank = 0; rank < 2; ++rank) {
            half_buffer[h][rank]  = buffer_t[rank].slice(1, first, n);
            half_staging[h][rank] = staging_t[rank].slice(1, first, n);
        }
    }
    set_device(ec, 1);
    DeviceBuffer skew(64u << 20);
    synchronize_both(ec);
    for (int h = 0; h < 2; ++h) {
        set_device(ec, 1);
        cuda_check(cudaMemsetAsync(skew.p, h + 1, skew.bytes, ec.dev[1]->stream), "skew memset");
        ops::allreduce_sum_begin(half_buffer[h], half_staging[h], ec, host, h);
    }
    ops::allreduce_sum_receive(ec, host, 0);
    ops::allreduce_sum_receive(ec, host, 1);
    int failures = 0;
    if (exchange.sum_open(0) || exchange.sum_open(1)) {
        std::cerr << label << ": a lane is still open after allreduce_sum_receive\n";
        ++failures;
    }
    std::array<std::vector<std::uint16_t>, 2> own, peer;
    for (int rank = 0; rank < 2; ++rank) {
        set_device(ec, rank);
        cuda_synchronize(ec.dev[rank]->stream);
        own[rank]  = from_device<std::uint16_t>(buffer[rank]->data(), count);
        peer[rank] = from_device<std::uint16_t>(staging[rank]->data(), count);
    }
    for (int rank = 0; rank < 2; ++rank) {
        const std::string r = " rank " + std::to_string(rank);
        failures +=
            verify_exact((std::string(label) + r + " own operand").c_str(), own[rank], input[rank]);
        failures += verify_exact((std::string(label) + r + " peer operand").c_str(), peer[rank],
                                 input[1 - rank]);
    }
    for (int rank = 0; rank < 2; ++rank) {
        set_device(ec, rank);
        ops::residual_add(staging_t[rank], buffer_t[rank], ec.dev[rank]->stream);
    }
    synchronize_both(ec);
    const auto widen = [](std::uint16_t b) {
        const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
        float v               = 0.0F;
        std::memcpy(&v, &u, sizeof(v));
        return v;
    };
    std::vector<std::uint16_t> oracle(count);
    for (std::size_t i = 0; i < count; ++i) {
        const volatile float sum = widen(input[0][i]) + widen(input[1][i]);
        oracle[i]                = f32_to_bf16(sum);
    }
    for (int rank = 0; rank < 2; ++rank) {
        set_device(ec, rank);
        const auto result = from_device<std::uint16_t>(buffer[rank]->data(), count);
        failures += verify_exact(
            (std::string(label) + " rank " + std::to_string(rank) + " folded sum").c_str(), result,
            oracle);
    }
    return failures;
}

// With PeerLanes attached next to a HostExchange, a split-phase sum opens on the
// lanes, never on the HostExchange, and allreduce_sum_finish closes it there.
int run_peer_lane_selection(const ExecutionContext& ec, const ops::PeerEvents& events,
                            const ops::PeerLanes& lanes, const ops::HostExchange& exchange) {
    constexpr std::int32_t ne0 = 16, ne1 = 8;
    const std::size_t bytes = static_cast<std::size_t>(ne0) * ne1 * 2;
    std::array<std::unique_ptr<GuardedDeviceBuffer>, 2> buffer, staging;
    std::array<Tensor, 2> buffer_t, staging_t;
    const std::vector<std::uint16_t> zeros(bytes / 2, 0);
    for (int rank = 0; rank < 2; ++rank) {
        set_device(ec, rank);
        buffer[rank]  = std::make_unique<GuardedDeviceBuffer>(bytes);
        staging[rank] = std::make_unique<GuardedDeviceBuffer>(bytes);
        buffer[rank]->copy_from_host(zeros.data(), bytes);
        buffer_t[rank]  = Tensor(buffer[rank]->data(), DType::BF16, {ne0, ne1});
        staging_t[rank] = Tensor(staging[rank]->data(), DType::BF16, {ne0, ne1});
    }
    synchronize_both(ec);
    int failures = 0;
    if (!ops::allreduce_sum_split_available(ec, events)) {
        std::cerr << "peer lane selection: split all-reduce unavailable\n";
        return 1;
    }
    ops::allreduce_sum_begin(buffer_t, staging_t, ec, events, 1);
    if (!lanes.sum_open(1) || exchange.sum_open(1)) {
        std::cerr << "peer lane selection: lane 1 did not open on the PeerLanes\n";
        ++failures;
    }
    ops::allreduce_sum_finish(ec, events, 1);
    if (lanes.sum_open(1) || exchange.sum_open(1)) {
        std::cerr << "peer lane selection: lane 1 still open after finish\n";
        ++failures;
    }
    synchronize_both(ec);
    return failures;
}

// The pipelined prefill exchange (HostExchange::begin_sum_f32 / columns_ready / finish_sum_f32).
// Oracle, exact: S = fl32(n(a) + n(b)) with n the payload's rounding (FP16: the host's _Float16
// conversion of the scaled value; INT8: below); both ranks hold S and RNE_bf16(S). `calls`
// back-to-back calls on the same buffers (call k sums call k-1's S with itself), each rank
// reporting its columns in its own groups; with `mixed`, an allreduce_sum_f32 through the same
// HostExchange (pull path, shared pinned buffers) follows.
// The FP16 payload: f16(sat(v * 2^-k)) * 2^k with k = 2.
float narrow_host(float v) {
    constexpr int k = 2;
    float x         = std::ldexp(v, -k);
    if (std::fabs(x) > 65504.0F) { x = std::copysign(65504.0F, x); }
    return std::ldexp(static_cast<float>(static_cast<_Float16>(x)), k);
}

// INT8 payload (opt-in): per column, 32-row blocks; s = fp16 rounded up of min(max(amax / 127,
// 2^-14), 65504), q = rint(x / s) clamped to [-127, 127], value q * s; an all-zero block is 0; a
// block with NaN or Inf is NaN. Every float operation is rounded on its own (volatile), as the
// device kernel does (no contraction). Columns whose rows are not a multiple of 32 use the FP16
// payload, as begin_sum_f32 does.
std::vector<float> narrow_columns_host(const std::vector<float>& v, std::int32_t rows,
                                       ops::HostExchange::Payload payload) {
    using Payload = ops::HostExchange::Payload;
    std::vector<float> out(v.size());
    if (payload != Payload::INT8 || rows % 32 != 0) {
        for (std::size_t i = 0; i < v.size(); ++i) { out[i] = narrow_host(v[i]); }
        return out;
    }
    for (std::size_t base = 0; base < v.size(); base += 32) {
        bool bad   = false;
        float amax = 0.0F;
        for (std::size_t j = 0; j < 32; ++j) {
            const float x = v[base + j];
            if (!std::isfinite(x)) { bad = true; }
            amax = std::fmax(amax, std::fabs(x));
        }
        if (bad) {
            for (std::size_t j = 0; j < 32; ++j) {
                out[base + j] = std::numeric_limits<float>::quiet_NaN();
            }
            continue;
        }
        if (amax == 0.0F) {
            for (std::size_t j = 0; j < 32; ++j) { out[base + j] = 0.0F; }
            continue;
        }
        volatile float s = amax / 127.0F;
        const float c    = std::fmin(std::fmax(s, 6.103515625e-05F), 65504.0F);
        _Float16 h       = static_cast<_Float16>(c);
        if (static_cast<float>(h) < c) { // round up: the next binary16 above
            std::uint16_t bits = 0;
            std::memcpy(&bits, &h, 2);
            ++bits;
            std::memcpy(&h, &bits, 2);
        }
        const float sf     = static_cast<float>(h);
        volatile float inv = 1.0F / sf;
        for (std::size_t j = 0; j < 32; ++j) {
            volatile float prod = v[base + j] * inv;
            // The code is an integer: a code of zero is +0 whatever the sign of x.
            const float q = static_cast<float>(
                static_cast<int>(std::fmin(std::fmax(std::nearbyint(prod), -127.0F), 127.0F)));
            volatile float val = q * sf;
            out[base + j]      = val;
        }
    }
    return out;
}

int run_pipelined_case(const char* label, std::int32_t ne0, std::int32_t ne1,
                       ops::HostExchange::Payload payload,
                       const std::array<std::vector<std::int32_t>, 2>& groups, int calls,
                       bool mixed, std::uint32_t seed, const ExecutionContext& ec,
                       ops::HostExchange& exchange, const ops::PeerEvents& events,
                       const std::vector<std::int32_t>& combines = {}) {
    const std::size_t count = static_cast<std::size_t>(ne0) * static_cast<std::size_t>(ne1);
    auto a                  = make_partial(count, seed);
    auto b                  = make_partial(count, seed + 1);
    RankBuffers buffers(ec, ne0, ne1);
    buffers.upload(ec, a, b);
    set_device(ec, 1);
    DeviceBuffer skew(64u << 20);
    synchronize_both(ec);
    std::vector<float> sum(count);
    for (int call = 0; call < calls; ++call) {
        const auto na = narrow_columns_host(a, ne0, payload);
        const auto nb = narrow_columns_host(b, ne0, payload);
        for (std::size_t i = 0; i < count; ++i) {
            const volatile float s = na[i] + nb[i];
            sum[i]                 = s;
        }
        a = sum;
        b = sum;
        if (!exchange.begin_sum_f32(buffers.partial_t, buffers.staging_t, &buffers.out_t, payload,
                                    ec)) {
            std::cerr << label << ": begin_sum_f32 refused an eager call\n";
            return 1;
        }
        // Rank 1 lags (a long memset ahead of its groups) so that the groups really interleave.
        set_device(ec, 1);
        cuda_check(cudaMemsetAsync(skew.p, call, skew.bytes, ec.dev[1]->stream), "skew memset");
        for (int rank = 0; rank < 2; ++rank) {
            std::int64_t first = 0;
            for (const std::int32_t n : groups[rank]) {
                exchange.columns_ready(rank, first, n);
                first += n;
            }
        }
        // Early combines of leading columns (combine_columns); finish combines the rest.
        for (const std::int32_t n : combines) {
            if (exchange.combine_columns(n) !=
                (payload == ops::HostExchange::Payload::FP16 || ne0 % 32 != 0)) {
                std::cerr << label << ": combine_columns accepted the wrong payload\n";
                return 1;
            }
        }
        exchange.finish_sum_f32();
    }
    if (mixed) {
        ops::allreduce_sum_f32(buffers.partial_t, buffers.staging_t, &buffers.out_t, ec, events);
        for (std::size_t i = 0; i < count; ++i) {
            const volatile float s = a[i] + b[i];
            sum[i]                 = s;
        }
    }
    synchronize_both(ec);
    Expected expected;
    expected.sum = f32_bits(sum);
    expected.bf16.resize(count);
    for (std::size_t i = 0; i < count; ++i) { expected.bf16[i] = f32_to_bf16(sum[i]); }
    return buffers.verify(ec, label, expected, true);
}

// INT8 payload blocks at the edges, one call: an all-zero column, subnormal-only and tiny blocks, a
// value beyond the scale range (saturates to 127 * 65504), a NaN and an Inf (each turns its 32-row
// block into NaN on both ranks).
int run_int8_special_case(const ExecutionContext& ec, ops::HostExchange& exchange,
                          const char* route_label = nullptr) {
    using Payload              = ops::HostExchange::Payload;
    constexpr std::int32_t ne0 = 64;
    constexpr std::int32_t ne1 = 6;
    const std::size_t count    = static_cast<std::size_t>(ne0) * ne1;
    auto a                     = make_partial(count, 401u);
    auto b                     = make_partial(count, 402u);
    for (std::int32_t i = 0; i < ne0; ++i) {
        a[static_cast<std::size_t>(i)]           = 0.0F;
        b[static_cast<std::size_t>(i)]           = 0.0F;
        a[static_cast<std::size_t>(ne0 + i)]     = 1.0e-40F;
        b[static_cast<std::size_t>(ne0 + i)]     = 1.0e-30F;
        a[static_cast<std::size_t>(2 * ne0 + i)] = 1.0F;
    }
    a[static_cast<std::size_t>(2 * ne0 + 7)]  = 1.0e8F;
    a[static_cast<std::size_t>(3 * ne0 + 5)]  = std::numeric_limits<float>::quiet_NaN();
    a[static_cast<std::size_t>(4 * ne0 + 40)] = std::numeric_limits<float>::infinity();
    RankBuffers buffers(ec, ne0, ne1);
    buffers.upload(ec, a, b);
    const auto na = narrow_columns_host(a, ne0, Payload::INT8);
    const auto nb = narrow_columns_host(b, ne0, Payload::INT8);
    std::vector<float> sum(count);
    for (std::size_t i = 0; i < count; ++i) {
        const volatile float v = na[i] + nb[i];
        sum[i]                 = v;
    }
    if (!exchange.begin_sum_f32(buffers.partial_t, buffers.staging_t, &buffers.out_t, Payload::INT8,
                                ec)) {
        std::cerr << "int8 edge blocks: begin_sum_f32 refused an eager call\n";
        return 1;
    }
    exchange.columns_ready(0, 0, ne1);
    exchange.columns_ready(1, 0, 3);
    exchange.columns_ready(1, 3, 3);
    exchange.finish_sum_f32();
    synchronize_both(ec);
    int failures = 0;
    for (int rank = 0; rank < 2; ++rank) {
        set_device(ec, rank);
        const auto got = from_device<std::uint32_t>(buffers.partial[rank]->data(), count);
        const auto out = from_device<std::uint16_t>(buffers.out[rank]->data(), count);
        int bad        = 0;
        for (std::size_t i = 0; i < count; ++i) {
            float g = 0.0F;
            std::memcpy(&g, &got[i], 4);
            std::uint32_t want = 0;
            std::memcpy(&want, &sum[i], 4);
            const bool ok = std::isnan(sum[i]) ? std::isnan(g) && (out[i] & 0x7FFFu) > 0x7F80u
                                               : got[i] == want && out[i] == f32_to_bf16(sum[i]);
            if (!ok && bad++ < 4) {
                std::cerr << "int8 edge blocks rank " << rank << " [" << i % ne0 << "," << i / ne0
                          << "]: got " << g << " want " << sum[i] << '\n';
            }
        }
        failures += bad != 0 ? 1 : 0;
        const std::string prefix =
            std::string("int8 edge blocks ") + (route_label != nullptr ? route_label : "pinned");
        failures += buffers.staging[rank]->verify_guards(prefix + " staging");
        failures += buffers.partial[rank]->verify_guards(prefix + " partial");
        failures += buffers.out[rank]->verify_guards(prefix + " out");
    }
    std::cout << "pipelined int8 edge blocks (zero, subnormal, saturated, NaN, Inf): "
              << (failures ? "FAIL" : "ok") << '\n';
    if (route_label != nullptr) {
        std::cerr << "packed matrix route=" << route_label
                  << " payload=int8 shape=64x6 case=int8-edge result="
                  << (failures ? "FAIL" : "pass") << '\n';
    }
    return failures;
}

// ---- Packed Q3/Q4 qualification and direct-attachment guards --------------------------------

using Payload = ops::HostExchange::Payload;
using Route   = ops::HostExchange::Route;

const char* payload_name(Payload payload) { return payload == Payload::FP16 ? "fp16" : "int8"; }

const char* route_name(Route route) { return route == Route::DirectColumns ? "direct" : "pinned"; }

Payload effective_payload(Payload payload, std::int32_t rows) {
    return payload == Payload::INT8 && rows % 32 != 0 ? Payload::FP16 : payload;
}

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

void clear_wrapper_state() {
    g_transfer_intercept.active.store(false, std::memory_order_release);
    g_transfer_intercept.intercepted.store(false, std::memory_order_release);
    g_transfer_intercept.prepended_wait.store(false, std::memory_order_release);
    g_transfer_intercept.source     = nullptr;
    g_transfer_intercept.kind       = cudaMemcpyDefault;
    g_transfer_intercept.gate_event = nullptr;
    g_abandon_bypass.active.store(false, std::memory_order_release);
    g_abandon_bypass.bypass_stream = nullptr;
    g_abandon_bypass.bypassed.store(0, std::memory_order_release);
}

bool query_event_state(cudaEvent_t event, bool& complete) {
    const cudaError_t status = cudaEventQuery(event);
    if (status == cudaSuccess) {
        complete = true;
        return true;
    }
    if (status == cudaErrorNotReady) {
        complete = false;
        (void)cudaGetLastError();
        return true;
    }
    complete = false;
    std::cerr << "event query failed: " << cudaGetErrorString(status) << '\n';
    return false;
}

// Independent oracle for one packed exchange: narrow each rank's FP32 partials with the codec's
// exact host definition, add in FP32 once, round to BF16 once. Never compares routes.
Expected oracle_for_payload(const std::vector<float>& a, const std::vector<float>& b,
                            std::int32_t rows, Payload payload) {
    const auto na = narrow_columns_host(a, rows, payload);
    const auto nb = narrow_columns_host(b, rows, payload);
    std::vector<float> sum(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        const volatile float s = na[i] + nb[i];
        sum[i]                 = s;
    }
    Expected out;
    out.sum = f32_bits(sum);
    out.bf16.resize(sum.size());
    for (std::size_t i = 0; i < sum.size(); ++i) { out.bf16[i] = f32_to_bf16(sum[i]); }
    return out;
}

std::uint16_t fp16_narrow_bits_host(float v) {
    float x = std::ldexp(v, -2);
    if (std::fabs(x) > 65504.0F) { x = std::copysign(65504.0F, x); }
    const _Float16 h   = static_cast<_Float16>(x);
    std::uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

// The packed bytes a rank sends for its narrow payload, from the same codec definition as
// narrow_columns_host: FP16 scaled/saturated RNE bits, or INT8 codes with an upward-rounded FP16
// scale per 32-row block and column; rows not a multiple of 32 use the FP16 payload.
std::vector<std::uint8_t> pack_columns_host(const std::vector<float>& v, std::int32_t rows,
                                            std::int32_t columns, Payload payload) {
    if (effective_payload(payload, rows) == Payload::FP16) {
        std::vector<std::uint8_t> out(v.size() * 2);
        for (std::size_t i = 0; i < v.size(); ++i) {
            const std::uint16_t bits = fp16_narrow_bits_host(v[i]);
            std::memcpy(out.data() + i * 2, &bits, 2);
        }
        return out;
    }
    const std::size_t column_bytes =
        static_cast<std::size_t>(rows + rows / 16); // rows + rows / 32 half scales
    std::vector<std::uint8_t> out(static_cast<std::size_t>(columns) * column_bytes);
    for (std::int32_t col = 0; col < columns; ++col) {
        std::byte* const base =
            reinterpret_cast<std::byte*>(out.data()) + static_cast<std::size_t>(col) * column_bytes;
        auto* const codes  = reinterpret_cast<std::int8_t*>(base);
        auto* const scales = reinterpret_cast<std::uint16_t*>(base + rows);
        for (std::int32_t block = 0; block < rows / 32; ++block) {
            bool bad   = false;
            float amax = 0.0F;
            for (std::int32_t j = 0; j < 32; ++j) {
                const float x = v[static_cast<std::size_t>(col) * rows + block * 32 + j];
                if (!std::isfinite(x)) { bad = true; }
                amax = std::fmax(amax, std::fabs(x));
            }
            if (bad) {
                scales[block] = 0x7E00U; // quiet NaN: the block becomes NaN
                for (std::int32_t j = 0; j < 32; ++j) { codes[block * 32 + j] = 0; }
                continue;
            }
            if (amax == 0.0F) {
                scales[block] = 0;
                for (std::int32_t j = 0; j < 32; ++j) { codes[block * 32 + j] = 0; }
                continue;
            }
            volatile float s    = amax / 127.0F;
            const float c       = std::fmin(std::fmax(s, 6.103515625e-05F), 65504.0F);
            _Float16 h          = static_cast<_Float16>(c);
            std::uint16_t hbits = 0;
            std::memcpy(&hbits, &h, 2);
            if (static_cast<float>(h) < c) {
                ++hbits;
                std::memcpy(&h, &hbits, 2);
            }
            scales[block]      = hbits;
            const float sf     = static_cast<float>(h);
            volatile float inv = 1.0F / sf;
            for (std::int32_t j = 0; j < 32; ++j) {
                const float x       = v[static_cast<std::size_t>(col) * rows + block * 32 + j];
                volatile float prod = x * inv;
                const int q =
                    static_cast<int>(std::fmin(std::fmax(std::nearbyint(prod), -127.0F), 127.0F));
                codes[block * 32 + j] = static_cast<std::int8_t>(q);
            }
        }
    }
    return out;
}

struct PinnedHostBuffer {
    void* ptr         = nullptr;
    std::size_t bytes = 0;

    explicit PinnedHostBuffer(std::size_t n) : bytes(n) {
        if (n != 0) {
            const cudaError_t status = cudaHostAlloc(&ptr, n, cudaHostAllocPortable);
            if (status != cudaSuccess) {
                throw std::runtime_error(std::string("cudaHostAlloc: ") +
                                         cudaGetErrorString(status));
            }
        }
    }

    ~PinnedHostBuffer() {
        if (ptr != nullptr) { (void)cudaFreeHost(ptr); }
    }

    PinnedHostBuffer(const PinnedHostBuffer&)            = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;

    std::byte* data() noexcept { return static_cast<std::byte*>(ptr); }

    const std::byte* data() const noexcept { return static_cast<const std::byte*>(ptr); }
};

struct DeviceAllocation {
    void* ptr         = nullptr;
    std::size_t bytes = 0;
    int device        = -1;

    DeviceAllocation(int dev, std::size_t n) : bytes(n), device(dev) {
        cuda_check(cudaSetDevice(dev), "device allocation set device");
        const cudaError_t status = cudaMalloc(&ptr, n);
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("cudaMalloc: ") + cudaGetErrorString(status));
        }
    }

    ~DeviceAllocation() {
        if (ptr != nullptr) {
            (void)cudaSetDevice(device);
            (void)cudaFree(ptr);
        }
    }

    DeviceAllocation(const DeviceAllocation&)            = delete;
    DeviceAllocation& operator=(const DeviceAllocation&) = delete;
};

struct OwnedEvents {
    std::array<cudaEvent_t, 2> event{nullptr, nullptr};

    ~OwnedEvents() {
        for (cudaEvent_t& e : event) {
            if (e != nullptr) { (void)cudaEventDestroy(e); }
        }
    }
};

// Holds the first packed transfer behind a gate event recorded after a bounded host callback on an
// independent nonblocking stream. The callback spins only on host atomics and a deadline.
struct GateHold {
    cudaStream_t stream = nullptr;
    cudaEvent_t event   = nullptr;
    bool armed          = false;

    void begin(int device, std::chrono::seconds budget) {
        cuda_check(cudaSetDevice(device), "gate cudaSetDevice");
        g_gate_hold.release.store(false, std::memory_order_release);
        g_gate_hold.expired.store(false, std::memory_order_release);
        g_gate_hold.running.store(false, std::memory_order_release);
        g_gate_hold.deadline = std::chrono::steady_clock::now() + budget;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "gate stream");
        cuda_check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "gate event");
        cuda_check(cudaLaunchHostFunc(stream, gate_hold_callback, nullptr), "gate callback");
        cuda_check(cudaEventRecord(event, stream), "gate event record");
        armed              = true;
        const auto started = std::chrono::steady_clock::now();
        while (!g_gate_hold.running.load(std::memory_order_acquire) &&
               std::chrono::steady_clock::now() - started < std::chrono::seconds(2)) {
            std::this_thread::yield();
        }
    }

    void release_now() {
        if (armed) { g_gate_hold.release.store(true, std::memory_order_release); }
    }

    void close() {
        if (stream != nullptr) {
            release_now();
            (void)cudaStreamSynchronize(stream);
        }
        if (event != nullptr) {
            (void)cudaEventDestroy(event);
            event = nullptr;
        }
        if (stream != nullptr) {
            (void)cudaStreamDestroy(stream);
            stream = nullptr;
        }
        armed = false;
    }

    ~GateHold() { close(); }
};

int verify_pinned_exact(const ExecutionContext& ec, const char* label, const void* pinned,
                        const Expected& expected) {
    (void)ec;
    int failures = 0;
    std::vector<std::uint32_t> got_sum(expected.sum.size());
    if (!got_sum.empty()) { std::memcpy(got_sum.data(), pinned, got_sum.size() * 4); }
    failures += verify_exact(label, got_sum, expected.sum);
    return failures;
}

// Q3: hold rank 0's only leading-group transfer across abandon, then immediately reuse the touched
// staging bytes and reopen without any host/device barrier. A correct abandonment keeps both ranks'
// compute streams behind the held transfer; bypassing the abandonment waits of a selected rank is
// the negative control and must let that rank's reuse event complete while the gate is still held.
int run_abandoned_reuse_case(const char* label, const ExecutionContext& ec,
                             ops::HostExchange& exchange, const ops::PeerEvents& events,
                             Payload payload, std::int32_t ne0, std::int32_t ne1,
                             const std::array<std::vector<std::int32_t>, 2>& groups,
                             std::uint32_t seed_initial, std::uint32_t seed_new,
                             int bypass_rank = -1) {
    clear_wrapper_state();
    const bool direct = exchange.direct_columns();
    const std::string base(label);
    int failures = 0;

    // Preallocate/warm the exchange on the same geometry/groups before the held window.
    failures += run_pipelined_case((base + " warmup").c_str(), ne0, ne1, payload, groups, 1, false,
                                   seed_initial ^ 0x5au, ec, exchange, events);
    if (failures != 0) { return failures; }

    const std::int32_t first_count = groups[0].empty() ? 0 : groups[0][0];
    if (first_count <= 0 || first_count > ne1) {
        std::cerr << base << ": invalid Q3 leading group\n";
        return 1;
    }
    const std::size_t count        = static_cast<std::size_t>(ne0) * static_cast<std::size_t>(ne1);
    const std::size_t total_bytes  = count * 4;
    const Payload effective        = effective_payload(payload, ne0);
    const std::size_t column_bytes = effective == Payload::INT8
                                         ? static_cast<std::size_t>(ne0 + ne0 / 16)
                                         : static_cast<std::size_t>(2 * ne0);
    const std::size_t group_bytes  = static_cast<std::size_t>(first_count) * column_bytes;
    const std::size_t receive_offset = 2 * count; // bytes: the second staging half, both routes
    if (receive_offset + group_bytes > total_bytes) {
        std::cerr << base << ": Q3 touched range exceeds staging\n";
        return 1;
    }

    const auto a                = make_partial(count, seed_initial);
    const auto b                = make_partial(count, seed_initial + 1);
    const auto new_a            = make_partial(count, seed_new);
    const auto new_b            = make_partial(count, seed_new + 1);
    const Expected old_expected = oracle_for_payload(a, b, ne0, payload);
    const Expected new_expected = oracle_for_payload(new_a, new_b, ne0, payload);
    if (new_expected.sum == old_expected.sum && new_expected.bf16 == old_expected.bf16) {
        std::cerr << base << ": Q3 changed inputs do not discriminate the successor\n";
        return 1;
    }

    PinnedHostBuffer new_host0(count * 4), new_host1(count * 4);
    std::memcpy(new_host0.data(), new_a.data(), count * 4);
    std::memcpy(new_host1.data(), new_b.data(), count * 4);
    PinnedHostBuffer snapshot0(group_bytes), snapshot1(group_bytes);

    RankBuffers buffers(ec, ne0, ne1);
    OwnedEvents reuse_events;
    for (int rank = 0; rank < 2; ++rank) {
        set_device(ec, rank);
        cuda_check(cudaEventCreateWithFlags(&reuse_events.event[rank], cudaEventDisableTiming),
                   "reuse event");
        buffers.staging[rank]->fill(0x3c);
        buffers.partial[rank]->fill(0x71);
        buffers.out[rank]->fill(0x2d);
    }
    synchronize_both(ec);
    buffers.upload(ec, a, b);

    GateHold gate;
    gate.begin(ec.dev[0]->device, std::chrono::seconds(10));

    g_transfer_intercept.source     = buffers.staging[0]->data();
    g_transfer_intercept.kind       = direct ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
    g_transfer_intercept.gate_event = gate.event;
    g_transfer_intercept.intercepted.store(false, std::memory_order_release);
    g_transfer_intercept.prepended_wait.store(false, std::memory_order_release);
    g_transfer_intercept.active.store(true, std::memory_order_release);

    if (!exchange.begin_sum_f32(buffers.partial_t, buffers.staging_t, &buffers.out_t, payload,
                                ec)) {
        g_transfer_intercept.active.store(false, std::memory_order_release);
        std::cerr << base << ": Q3 begin_sum_f32 refused an eager call\n";
        return 1;
    }
    try {
        exchange.columns_ready(0, 0, first_count);
    } catch (...) {
        g_transfer_intercept.active.store(false, std::memory_order_release);
        throw;
    }
    g_transfer_intercept.active.store(false, std::memory_order_release);

    failures += !g_transfer_intercept.intercepted.load() ? 1 : 0;
    failures += !g_transfer_intercept.prepended_wait.load() ? 1 : 0;
    if (!g_transfer_intercept.intercepted.load() || !g_transfer_intercept.prepended_wait.load()) {
        std::cerr << base << ": Q3 did not intercept the first packed transfer\n";
    }
    bool gate_complete = false;
    failures += !query_event_state(gate.event, gate_complete) ? 1 : 0;
    failures += gate_complete ? 1 : 0;
    if (gate_complete) { std::cerr << base << ": Q3 gate event was already complete\n"; }
    failures += g_gate_hold.running.load() ? 0 : 1;
    if (!g_gate_hold.running.load()) { std::cerr << base << ": Q3 hold callback is not active\n"; }

    // Abandon after only rank 0's leading group. In the negative control scope, the selected rank's
    // compute-stream retirement waits inside abandon_sum_f32 are bypassed.
    g_abandon_bypass.bypassed.store(0);
    g_abandon_bypass.bypass_stream = bypass_rank >= 0 ? ec.dev[bypass_rank]->stream : nullptr;
    g_abandon_bypass.active.store(bypass_rank >= 0, std::memory_order_release);
    exchange.abandon_sum_f32();
    g_abandon_bypass.active.store(false, std::memory_order_release);
    const int bypassed             = g_abandon_bypass.bypassed.load();
    g_abandon_bypass.bypass_stream = nullptr;

    constexpr int kSentinel[2] = {0x5a, 0xa5};
    for (int rank = 0; rank < 2; ++rank) {
        set_device(ec, rank);
        std::byte* const region = static_cast<std::byte*>(buffers.staging[rank]->data()) +
                                  (rank == 0 ? 0 : receive_offset);
        cuda_check(cudaMemsetAsync(region, kSentinel[rank], group_bytes, ec.dev[rank]->stream),
                   "Q3 sentinel overwrite");
        cuda_check(cudaMemcpyAsync(rank == 0 ? snapshot0.data() : snapshot1.data(), region,
                                   group_bytes, cudaMemcpyDeviceToHost, ec.dev[rank]->stream),
                   "Q3 sentinel snapshot");
        cuda_check(cudaEventRecord(reuse_events.event[rank], ec.dev[rank]->stream),
                   "Q3 reuse event");
        cuda_check(cudaMemcpyAsync(buffers.partial[rank]->data(),
                                   rank == 0 ? new_host0.data() : new_host1.data(), count * 4,
                                   cudaMemcpyHostToDevice, ec.dev[rank]->stream),
                   "Q3 changed input upload");
    }

    if (!exchange.begin_sum_f32(buffers.partial_t, buffers.staging_t, &buffers.out_t, payload,
                                ec)) {
        std::cerr << base << ": Q3 successor begin_sum_f32 refused an eager call\n";
        return 1;
    }
    for (int rank = 0; rank < 2; ++rank) {
        std::int64_t first = 0;
        for (const std::int32_t n : groups[rank]) {
            exchange.columns_ready(rank, first, n);
            first += n;
        }
    }
    const bool expected_combine = effective == Payload::FP16;
    const bool combined         = exchange.combine_columns(first_count);
    if (combined != expected_combine) {
        std::cerr << base << ": Q3 successor combine_columns returned the wrong payload result\n";
        ++failures;
    }
    exchange.finish_sum_f32();

    const auto observe_started = std::chrono::steady_clock::now();
    bool early[2]              = {false, false};
    bool observe_ok            = true;
    for (;;) {
        for (int rank = 0; rank < 2; ++rank) {
            if (early[rank]) { continue; }
            bool complete = false;
            if (!query_event_state(reuse_events.event[rank], complete)) {
                observe_ok = false;
            } else if (complete) {
                early[rank] = true;
            }
        }
        if (bypass_rank >= 0 && early[bypass_rank]) { break; }
        if (bypass_rank < 0 && (early[0] || early[1])) { break; }
        if (std::chrono::steady_clock::now() - observe_started >= std::chrono::milliseconds(100)) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (!observe_ok) { ++failures; }
    bool gate_still_complete = false;
    failures += !query_event_state(gate.event, gate_still_complete) ? 1 : 0;
    if (gate_still_complete) {
        std::cerr << base << ": Q3 gate completed before release\n";
        ++failures;
    }
    if (g_gate_hold.expired.load()) {
        std::cerr << base << ": Q3 hold callback expired before release\n";
        ++failures;
    }

    gate.release_now();
    cuda_check(cudaStreamSynchronize(gate.stream), "Q3 gate stream sync");
    synchronize_both(ec);

    if (bypass_rank >= 0) {
        if (!early[bypass_rank]) {
            std::cerr << base << ": Q3 negative control did not detect early reuse on rank "
                      << bypass_rank << '\n';
            ++failures;
        }
        if (early[1 - bypass_rank]) {
            std::cerr << base << ": Q3 negative control observed early reuse on the intact rank\n";
            ++failures;
        }
        if (bypassed <= 0) {
            std::cerr << base << ": Q3 negative control bypassed no retirement wait on rank "
                      << bypass_rank << '\n';
            ++failures;
        }
    } else {
        if (early[0] || early[1]) {
            std::cerr << base << ": Q3 reuse write completed while the old transfer was held\n";
            ++failures;
        }
        for (int rank = 0; rank < 2; ++rank) {
            const std::byte* snap = rank == 0 ? snapshot0.data() : snapshot1.data();
            std::size_t bad       = 0;
            for (std::size_t i = 0; i < group_bytes; ++i) {
                if (snap[i] != static_cast<std::byte>(kSentinel[rank])) { ++bad; }
            }
            if (bad != 0) {
                std::cerr << base << ": Q3 rank " << rank << " sentinel snapshot has " << bad
                          << " wrong bytes\n";
                ++failures;
            }
        }
        failures += buffers.verify(ec, base.c_str(), new_expected, true);
    }

    clear_wrapper_state();
    return failures;
}

// Q4: a delayed previous consumer on the stream whose receive half round 2's reversed leader will
// overwrite, with a stream-ordered snapshot of the old receive half; then back-to-back re-begin on
// the same staging with asymmetric rounds and an early common-prefix combine.
int run_delayed_consumer_case(const char* label, const ExecutionContext& ec,
                              ops::HostExchange& exchange, const ops::PeerEvents& events,
                              Payload payload, std::int32_t ne0, std::int32_t ne1,
                              const std::array<std::vector<std::int32_t>, 2>& round2_groups,
                              std::int32_t early_prefix, std::uint32_t seed1, std::uint32_t seed2) {
    clear_wrapper_state();
    const std::string base(label);
    int failures            = 0;
    const std::size_t count = static_cast<std::size_t>(ne0) * static_cast<std::size_t>(ne1);
    const Payload effective = effective_payload(payload, ne0);
    const std::size_t old_receive_bytes =
        effective == Payload::INT8
            ? static_cast<std::size_t>(ne1) * static_cast<std::size_t>(ne0 + ne0 / 16)
            : 2 * count;
    if (2 * count + old_receive_bytes > count * 4) {
        std::cerr << base << ": Q4 receive-half snapshot exceeds staging\n";
        return 1;
    }

    const auto a1            = make_partial(count, seed1);
    const auto b1            = make_partial(count, seed1 + 1);
    const auto a2            = make_partial(count, seed2);
    const auto b2            = make_partial(count, seed2 + 1);
    const Expected expected1 = oracle_for_payload(a1, b1, ne0, payload);
    const Expected expected2 = oracle_for_payload(a2, b2, ne0, payload);
    if (expected1.sum == expected2.sum && expected1.bf16 == expected2.bf16) {
        std::cerr << base << ": Q4 rounds do not discriminate stale data\n";
        return 1;
    }
    const std::vector<std::uint8_t> expected_packed_peer = pack_columns_host(b1, ne0, ne1, payload);
    if (expected_packed_peer.size() != old_receive_bytes) {
        std::cerr << base << ": Q4 packed oracle length mismatch\n";
        return 1;
    }

    RankBuffers buffers(ec, ne0, ne1);
    for (int rank = 0; rank < 2; ++rank) {
        set_device(ec, rank);
        buffers.staging[rank]->fill(0x3c);
        buffers.out[rank]->fill(0x2d);
    }
    synchronize_both(ec);
    buffers.upload(ec, a1, b1);

    PinnedHostBuffer round1_partial0(count * 4), round1_partial1(count * 4);
    PinnedHostBuffer round1_out0(count * 2), round1_out1(count * 2);
    PinnedHostBuffer old_receive_snapshot(old_receive_bytes);
    PinnedHostBuffer round2_host0(count * 4), round2_host1(count * 4);
    std::memcpy(round2_host0.data(), a2.data(), count * 4);
    std::memcpy(round2_host1.data(), b2.data(), count * 4);

    DeviceAllocation delay0(ec.dev[0]->device, std::size_t{128} << 20);
    DeviceAllocation delay1(ec.dev[1]->device, std::size_t{64} << 20);

    // Round 1: rank 0 leads; rank 1's production is deliberately delayed on its compute stream.
    if (!exchange.begin_sum_f32(buffers.partial_t, buffers.staging_t, &buffers.out_t, payload,
                                ec)) {
        std::cerr << base << ": Q4 round1 begin_sum_f32 refused an eager call\n";
        return 1;
    }
    exchange.columns_ready(0, 0, ne1);
    set_device(ec, 1);
    cuda_check(cudaMemsetAsync(delay1.ptr, 1, delay1.bytes, ec.dev[1]->stream),
               "Q4 delayed rank-1 producer");
    exchange.columns_ready(1, 0, ne1);
    exchange.finish_sum_f32();

    // Snapshot round 1 results without a host barrier.
    for (int rank = 0; rank < 2; ++rank) {
        set_device(ec, rank);
        cuda_check(cudaMemcpyAsync(rank == 0 ? round1_partial0.data() : round1_partial1.data(),
                                   buffers.partial[rank]->data(), count * 4, cudaMemcpyDeviceToHost,
                                   ec.dev[rank]->stream),
                   "Q4 round1 partial snapshot");
        cuda_check(cudaMemcpyAsync(rank == 0 ? round1_out0.data() : round1_out1.data(),
                                   buffers.out[rank]->data(), count * 2, cudaMemcpyDeviceToHost,
                                   ec.dev[rank]->stream),
                   "Q4 round1 output snapshot");
    }

    // Delayed previous consumer on rank 0's stream (whose receive half rank 1's reversed lead will
    // overwrite): a bounded device workload then a stream-ordered snapshot of the old receive half,
    // both before round 2's begun_ record.
    set_device(ec, 0);
    cuda_check(cudaMemsetAsync(delay0.ptr, 2, delay0.bytes, ec.dev[0]->stream),
               "Q4 delayed old consumer");
    cuda_check(
        cudaMemcpyAsync(old_receive_snapshot.data(),
                        static_cast<const std::byte*>(buffers.staging[0]->data()) + 2 * count,
                        old_receive_bytes, cudaMemcpyDeviceToHost, ec.dev[0]->stream),
        "Q4 old receive half snapshot");
    // Changed round-2 inputs are stream-ordered on each rank's compute stream (no host barrier).
    for (int rank = 0; rank < 2; ++rank) {
        set_device(ec, rank);
        cuda_check(cudaMemcpyAsync(buffers.partial[rank]->data(),
                                   rank == 0 ? round2_host0.data() : round2_host1.data(), count * 4,
                                   cudaMemcpyHostToDevice, ec.dev[rank]->stream),
                   "Q4 round2 input upload");
    }

    // Round 2: back-to-back re-begin on the same staging, lead reversed (rank 1 first).
    if (!exchange.begin_sum_f32(buffers.partial_t, buffers.staging_t, &buffers.out_t, payload,
                                ec)) {
        std::cerr << base << ": Q4 round2 begin_sum_f32 refused an eager call\n";
        return 1;
    }
    std::array<std::int64_t, 2> next_first{0, 0};
    std::array<std::size_t, 2> next_group{0, 0};
    const auto report_until = [&](int rank, std::int64_t target) {
        while (next_first[rank] < target) {
            if (next_group[rank] >= round2_groups[rank].size()) {
                throw std::logic_error("Q4 group pattern does not cover the early prefix");
            }
            const std::int32_t n = round2_groups[rank][next_group[rank]++];
            exchange.columns_ready(rank, next_first[rank], n);
            next_first[rank] += n;
        }
    };
    const int leader = 1;
    report_until(leader, early_prefix);
    report_until(0, early_prefix);
    if ((next_first[0] >= ne1) && (next_first[1] >= ne1)) {
        std::cerr << base << ": Q4 early combine has no rank with a tail outstanding\n";
        ++failures;
    }
    const bool expected_combine = effective == Payload::FP16;
    const bool combined         = exchange.combine_columns(early_prefix);
    if (combined != expected_combine) {
        std::cerr << base << ": Q4 early combine_columns returned the wrong payload result\n";
        ++failures;
    }
    if (expected_combine) {
        bool threw       = false;
        bool threw_wrong = false;
        try {
            (void)exchange.combine_columns(1);
        } catch (const std::invalid_argument&) { threw = true; } catch (const std::exception&) {
            threw_wrong = true;
        }
        if (!threw || threw_wrong) {
            std::cerr << base << ": Q4 combine accepted columns past the common reported prefix\n";
            ++failures;
        }
    }
    const auto report_remaining = [&](int rank) {
        while (next_group[rank] < round2_groups[rank].size()) {
            const std::int32_t n = round2_groups[rank][next_group[rank]++];
            exchange.columns_ready(rank, next_first[rank], n);
            next_first[rank] += n;
        }
    };
    report_remaining(leader);
    report_remaining(0);
    if (next_first[0] != ne1 || next_first[1] != ne1) {
        std::cerr << base << ": Q4 round2 groups do not cover the width\n";
        ++failures;
    }
    exchange.finish_sum_f32();
    synchronize_both(ec);

    failures += verify_pinned_exact(ec, (base + " round1 partial rank 0").c_str(),
                                    round1_partial0.data(), expected1);
    failures += verify_pinned_exact(ec, (base + " round1 partial rank 1").c_str(),
                                    round1_partial1.data(), expected1);
    for (int rank = 0; rank < 2; ++rank) {
        std::vector<std::uint16_t> got(expected1.bf16.size());
        std::memcpy(got.data(), rank == 0 ? round1_out0.data() : round1_out1.data(),
                    got.size() * 2);
        failures += verify_exact((base + " round1 bf16 rank " + std::to_string(rank)).c_str(), got,
                                 expected1.bf16);
    }
    std::vector<std::uint8_t> old_got(old_receive_bytes);
    std::memcpy(old_got.data(), old_receive_snapshot.data(), old_receive_bytes);
    failures +=
        verify_exact((base + " old receive half snapshot").c_str(), old_got, expected_packed_peer);
    failures += buffers.verify(ec, (base + " round2").c_str(), expected2, true);
    return failures;
}

struct PackedCase {
    const char* name;
    std::int32_t rows;
    std::int32_t columns;
    Payload payload;
    std::array<std::vector<std::int32_t>, 2> groups;
    std::int32_t early_prefix;
};

struct PackedMatrixResult {
    int failures     = 0;
    int q3_cases     = 0;
    int q4_cases     = 0;
    int neg_controls = 0;
    bool ran         = false;
};

PackedMatrixResult run_packed_qualification_matrix(const ExecutionContext& ec, Route route) {
    clear_wrapper_state();
    PackedMatrixResult result;
    const bool direct = route == Route::DirectColumns;
    std::cerr << "packed qualification route=" << route_name(route)
              << " peer_access=" << (ec.peer_access ? "active" : "inactive") << '\n';

    // Maximum staging size used below: [2560,4096] FP32. Pinned allocates it once; direct needs 0.
    const std::size_t max_bytes = std::size_t{2560} * 4096 * 4;
    ops::HostExchange::Capacity capacity;
    if (!direct) { capacity = exchange_capacity(max_bytes); }
    ops::HostExchange exchange(ec, capacity, ops::HostExchange::kChunkBytes,
                               /*read_by_kernel=*/false, route, Payload::FP16);
    ops::PeerEvents events(ec);
    events.attach_host_exchange(&exchange);

    auto record = [&](const std::string& label, int case_failures, const char* kind) {
        result.failures += case_failures;
        std::cerr << "packed matrix route=" << route_name(route) << " case=" << kind << " " << label
                  << " result=" << (case_failures ? "FAIL" : "pass") << '\n';
    };

    // The independent oracles separate FP16, INT8 and ordinary FP32 on these operands.
    {
        const int rows          = 2560;
        const auto da           = make_partial(rows, 9101u);
        const auto db           = make_partial(rows, 9102u);
        const Expected fp16     = oracle_for_payload(da, db, rows, Payload::FP16);
        const Expected int8     = oracle_for_payload(da, db, rows, Payload::INT8);
        const Expected plain    = oracle(da, db, 1.0);
        const bool disc_payload = fp16.sum != int8.sum || fp16.bf16 != int8.bf16;
        const bool disc_plain   = fp16.sum != plain.sum || fp16.bf16 != plain.bf16;
        const bool disc_ok      = disc_payload && disc_plain;
        result.failures += check(disc_ok, "packed oracle operands do not discriminate payloads");
        std::cerr << "packed oracle discrimination route=" << route_name(route)
                  << " fp16_vs_int8=" << (disc_payload ? "differ" : "same")
                  << " packed_vs_fp32=" << (disc_plain ? "differ" : "same") << '\n';
    }

    struct MatrixCase {
        const char* label;
        std::int32_t rows;
        std::int32_t columns;
        Payload payload;
        std::array<std::vector<std::int32_t>, 2> groups;
        std::vector<std::int32_t> combines;
    };

    const std::vector<MatrixCase> matrix = {
        {"shape=2048x2560 payload=fp16 slices=2560",
         2048,
         2560,
         Payload::FP16,
         {{{2560}, {2560}}},
         {2560}},
        {"shape=2048x2560 payload=int8 slices=2560",
         2048,
         2560,
         Payload::INT8,
         {{{2560}, {2560}}},
         {2560}},
        {"shape=2560x4096 payload=fp16 slices=2048+2048",
         2560,
         4096,
         Payload::FP16,
         {{{2048, 2048}, {2048, 2048}}},
         {2048, 2048}},
        {"shape=2560x4096 payload=int8 slices=2048+2048",
         2560,
         4096,
         Payload::INT8,
         {{{2048, 2048}, {2048, 2048}}},
         {2048, 2048}},
        {"shape=2560x2048 payload=fp16 boundary=2048",
         2560,
         2048,
         Payload::FP16,
         {{{2048}, {2048}}},
         {}},
        {"shape=2560x2048 payload=int8 boundary=2048",
         2560,
         2048,
         Payload::INT8,
         {{{2048}, {2048}}},
         {}},
        {"shape=2560x3072 payload=fp16 slices=2048+1024",
         2560,
         3072,
         Payload::FP16,
         {{{2048, 1024}, {2048, 1024}}},
         {2048, 1024}},
        {"shape=2560x3072 payload=int8 slices=2048+1024",
         2560,
         3072,
         Payload::INT8,
         {{{2048, 1024}, {2048, 1024}}},
         {2048, 1024}},
        {"shape=17x5 payload=int8 fallback=fp16", 17, 5, Payload::INT8, {{{0, 5}, {2, 3}}}, {5}},
        {"shape=2049x64 payload=int8 fallback=fp16 groups=3",
         2049,
         64,
         Payload::INT8,
         {{{7, 25, 32}, {16, 16, 32}}},
         {7, 25}},
    };
    std::uint32_t seed = 500u;
    for (const MatrixCase& c : matrix) {
        const std::string text = c.label;
        const int case_failures =
            run_pipelined_case(("packed " + text).c_str(), c.rows, c.columns, c.payload, c.groups,
                               2, false, seed + static_cast<std::uint32_t>(result.q3_cases * 7), ec,
                               exchange, events, c.combines);
        record(text, case_failures, "pipelined");
        seed += 13u;
    }
    const int special_failures = run_int8_special_case(ec, exchange, route_name(route));
    result.failures += special_failures;

    // Q3/Q4 lifetime matrix: both payloads at the representative shapes, the 2048-column boundary,
    // the 3072 split threshold and both requested INT8 fallback extents.
    const std::array<std::vector<int32_t>, 2> asym_2048     = {{{256, 1792}, {1024, 1024}}};
    const std::array<std::vector<int32_t>, 2> asym_2560     = {{{256, 2304}, {1024, 1536}}};
    const std::array<std::vector<int32_t>, 2> asym_4096     = {{{256, 3840}, {1024, 3072}}};
    const std::array<std::vector<int32_t>, 2> split_3072    = {{{2048, 1024}, {2048, 1024}}};
    const std::array<std::vector<int32_t>, 2> fallback_17   = {{{3, 5}, {4, 4}}};
    const std::array<std::vector<int32_t>, 2> fallback_2049 = {{{7, 25, 32}, {16, 16, 32}}};
    const std::vector<PackedCase> cases                     = {
        {"shape=2048x2560 payload=fp16", 2048, 2560, Payload::FP16, asym_2560, 256},
        {"shape=2048x2560 payload=int8", 2048, 2560, Payload::INT8, asym_2560, 256},
        {"shape=2560x4096 payload=fp16", 2560, 4096, Payload::FP16, asym_4096, 256},
        {"shape=2560x4096 payload=int8", 2560, 4096, Payload::INT8, asym_4096, 256},
        {"shape=2560x2048 payload=fp16", 2560, 2048, Payload::FP16, asym_2048, 256},
        {"shape=2560x2048 payload=int8", 2560, 2048, Payload::INT8, asym_2048, 256},
        {"shape=2560x3072 payload=fp16", 2560, 3072, Payload::FP16, split_3072, 2048},
        {"shape=2560x3072 payload=int8", 2560, 3072, Payload::INT8, split_3072, 2048},
        {"shape=17x8 payload=int8 fallback=fp16", 17, 8, Payload::INT8, fallback_17, 3},
        {"shape=2049x64 payload=int8 fallback=fp16", 2049, 64, Payload::INT8, fallback_2049, 7},
    };
    for (const PackedCase& c : cases) {
        const std::string q3_label =
            std::string("route=") + route_name(route) + " " + c.name + " case=Q3";
        const int q3_failures =
            run_abandoned_reuse_case(q3_label.c_str(), ec, exchange, events, c.payload, c.rows,
                                     c.columns, c.groups, seed + 101u, seed + 211u);
        ++result.q3_cases;
        record(q3_label, q3_failures, "Q3");
        const std::string q4_label =
            std::string("route=") + route_name(route) + " " + c.name + " case=Q4";
        const int q4_failures = run_delayed_consumer_case(q4_label.c_str(), ec, exchange, events,
                                                          c.payload, c.rows, c.columns, c.groups,
                                                          c.early_prefix, seed + 307u, seed + 401u);
        ++result.q4_cases;
        record(q4_label, q4_failures, "Q4");
        seed += 17u;
    }

    // Representative negative controls: same Q3 schedule and check, bypassing only abandon's
    // retirement waits on the selected rank's compute stream.
    const PackedCase& neg = cases[0];
    for (const int rank : {0, 1}) {
        const std::string label = std::string("route=") + route_name(route) +
                                  " rank=" + std::to_string(rank) + " schedule=" + neg.name +
                                  " case=Q3-negative";
        const int neg_failures =
            run_abandoned_reuse_case(label.c_str(), ec, exchange, events, neg.payload, neg.rows,
                                     neg.columns, neg.groups, seed + 503u, seed + 601u, rank);
        ++result.neg_controls;
        result.failures += neg_failures;
        std::cerr << "packed Q3 negative control route=" << route_name(route) << " rank=" << rank
                  << " result=" << (neg_failures ? "FAIL" : "detected") << '\n';
    }
    std::cerr << "packed qualification route=" << route_name(route)
              << " q3_cases=" << result.q3_cases << " q4_cases=" << result.q4_cases
              << " negative_controls=" << result.neg_controls << " failures=" << result.failures
              << '\n';
    result.ran = true;
    return result;
}

int run_capture_refusal_case(const ExecutionContext& ec, ops::HostExchange& direct) {
    constexpr std::int32_t ne0 = 64, ne1 = 16;
    RankBuffers buffers(ec, ne0, ne1);
    const std::size_t count = static_cast<std::size_t>(ne0) * ne1;
    buffers.upload(ec, make_partial(count, 551u), make_partial(count, 552u));
    synchronize_both(ec);
    const DecodeGraphPeerBridge bridge(ec.dev[0]->device, ec.dev[1]->device);
    DecodeGraphDefinition definition;
    bool began = true;
    capture_two_devices(ec, bridge, definition, [&] {
        set_device(ec, 0);
        cuda_check(cudaMemsetAsync(buffers.staging[0]->data(), 0, 256, ec.dev[0]->stream),
                   "capture refusal memset r0");
        set_device(ec, 1);
        cuda_check(cudaMemsetAsync(buffers.staging[1]->data(), 0, 256, ec.dev[1]->stream),
                   "capture refusal memset r1");
        began = direct.begin_sum_f32(buffers.partial_t, buffers.staging_t, &buffers.out_t,
                                     Payload::INT8, ec);
    });
    int failures = 0;
    if (began) {
        std::cerr << "direct attachment: captured begin_sum_f32 enqueued packed work\n";
        ++failures;
    }
    if (direct.columns_done(0) != 0 || direct.columns_done(1) != 0) {
        std::cerr << "direct attachment: refused captured begin left an open call\n";
        ++failures;
    }
    if (definition.node_count() != 2) {
        std::cerr << "direct attachment: captured begin added graph nodes (got "
                  << definition.node_count() << ", expected 2 memsets)\n";
        ++failures;
    }
    synchronize_both(ec);
    return failures;
}

// Task 2: with a DirectColumns/INT8 exchange attached through its PeerEvents, ordinary eager,
// split-lane, captured copy, captured mailbox and interleaved exchanges keep their uncompressed
// FP32/BF16 semantics and the capture guard still refuses packed work.
int run_direct_attachment_guards(const ExecutionContext& ec, bool peer_active,
                                 bool require_direct) {
    clear_wrapper_state();
    int failures = 0;
    if (!peer_active) {
        std::cout << "direct attachment eager/capture: skipped (no peer access)\n";
        if (require_direct) {
            std::cerr << "FAIL: direct attachment guards require effective peer access\n";
            return 1;
        }
        return 0;
    }
    ops::HostExchange direct(ec, {}, 4096, /*read_by_kernel=*/false, Route::DirectColumns,
                             Payload::INT8);
    ops::PeerEvents direct_events(ec);
    direct_events.attach_host_exchange(&direct);
    if (direct.capacity() != 0 || !direct.direct_columns() || direct.payload() != Payload::INT8 ||
        direct_events.host_exchange() != nullptr || direct_events.prefill_exchange() != &direct ||
        ops::eager_exchange(ec, direct_events) != nullptr) {
        std::cerr << "direct attachment: incorrect direct transport selection\n";
        ++failures;
    }

    ops::PeerEvents plain_events(ec);
    failures +=
        run_eager_case("direct attachment eager [2560]", kHidden, 1, 601u, true, ec, direct_events);
    failures += run_eager_case("direct attachment eager [2560,4]", kHidden, 4, 603u, true, ec,
                               direct_events);
    failures += run_eager_case("direct attachment eager [2560,8] fp32 only", kHidden, 8, 605u,
                               false, ec, direct_events);
    failures += run_eager_case("direct attachment eager [17,3] fp32 only", 17, 3, 607u, false, ec,
                               direct_events);
    failures += run_host_exchange_bf16_case("direct attachment bf16 [2560,33] x3", kHidden, 33, 3,
                                            609u, ec, plain_events, direct_events);

    // Captured copies stay on the staged path with the direct exchange attached.
    failures += run_captured_case("direct attachment captured copies [2560] stays staged", kHidden,
                                  1, 5, false, ec, direct_events, nullptr);
    failures += run_capture_refusal_case(ec, direct);

    // A FP32 [hidden, K+1] mailbox slot, as the Qwen4 Program sizes it (sizeof(float)).
    ops::PeerMailbox mailbox(ec, static_cast<std::size_t>(kHidden) * 4 * 4);
    ops::PeerEvents mailbox_events(ec);
    mailbox_events.attach_host_exchange(&direct);
    mailbox_events.attach_mailbox(&mailbox);
    failures += run_captured_case("direct attachment captured mailbox [2560]", kHidden, 1, 5, true,
                                  ec, mailbox_events, &mailbox);
    failures += run_captured_case("direct attachment captured mailbox [2560,3]", kHidden, 3, 3,
                                  true, ec, mailbox_events, &mailbox);
    failures += run_captured_case("direct attachment captured oversized stays staged", kHidden, 5,
                                  3, false, ec, mailbox_events, &mailbox);
    failures += run_interleaved_case(ec, plain_events, mailbox_events, mailbox);

    // Split-phase ordinary sums take PeerLanes next to the DirectColumns exchange.
    ops::PeerLanes lanes(ec, /*direct=*/true);
    direct_events.attach_peer_lanes(&lanes);
    if (!ops::allreduce_sum_split_available(ec, direct_events)) {
        std::cerr << "direct attachment: split all-reduce unavailable with PeerLanes\n";
        ++failures;
    }
    failures += run_peer_lane_selection(ec, direct_events, lanes, direct);
    failures += run_split_lane_case("direct attachment split lanes bf16 [2560,96] 32+64 x3",
                                    kHidden, 96, 32, 3, 615u, ec, direct_events);
    failures += run_split_f32_case("direct attachment split lanes fp32 [2560,48] 16+32 x3", kHidden,
                                   48, 16, 3, 617u, ec, direct_events);

    if (failures == 0 && peer_active) {
        std::cout << "direct attachment eager/capture: qualified\n";
    }
    clear_wrapper_state();
    return failures;
}

} // namespace

// HostExchange::copy, one way in each direction, sizes across many 4 KiB chunks, against the
// uploaded bytes; eager_exchange selects the attached exchange.
int run_host_copy_case(const ExecutionContext& ec, ops::HostExchange& exchange,
                       const ops::PeerEvents& events) {
    int failures = 0;
    if (ops::eager_exchange(ec, events) != &exchange) {
        std::cerr << "host copy: eager_exchange did not select the attached exchange\n";
        ++failures;
    }
    for (const std::size_t bytes :
         {std::size_t{1}, std::size_t{4096}, std::size_t{10001}, std::size_t{3} << 20}) {
        for (int from = 0; from < 2; ++from) {
            const int to = 1 - from;
            std::vector<std::uint8_t> host(bytes), back(bytes, 0);
            for (std::size_t i = 0; i < bytes; ++i) {
                host[i] = static_cast<std::uint8_t>(
                    (i * 131u + bytes + static_cast<std::size_t>(from) * 7u) & 0xFFu);
            }
            void* src = nullptr;
            void* dst = nullptr;
            cuda_check(cudaSetDevice(ec.dev[from]->device), "cudaSetDevice");
            cuda_check(cudaMalloc(&src, bytes), "cudaMalloc source");
            cuda_check(ninfer::try_copy_to_device(src, host.data(), bytes), "upload");
            cuda_check(cudaSetDevice(ec.dev[to]->device), "cudaSetDevice");
            cuda_check(cudaMalloc(&dst, bytes), "cudaMalloc destination");
            cuda_check(cudaMemset(dst, 0, bytes), "cudaMemset");
            // Both devices: the pageable upload of the source may still be in flight on its
            // device's default stream, which the exchange's non-blocking streams do not wait for.
            retire_staging(ec);
            cuda_check(cudaSetDevice(ec.dev[from]->device), "cudaSetDevice");
            cuda_check(cudaEventRecord(events.inputs_ready(from), ec.dev[from]->stream), "record");
            exchange.copy(from, src, dst, bytes, ec, events);
            cuda_check(cudaSetDevice(ec.dev[to]->device), "cudaSetDevice");
            cuda_check(cudaStreamSynchronize(ec.dev[to]->stream), "sync destination stream");
            cuda_check(cudaMemcpy(back.data(), dst, bytes, cudaMemcpyDeviceToHost), "download");
            if (back != host) {
                std::cerr << "host copy " << from << "->" << to << " " << bytes << " B: mismatch\n";
                ++failures;
            }
            cuda_check(cudaFree(dst), "cudaFree");
            cuda_check(cudaSetDevice(ec.dev[from]->device), "cudaSetDevice");
            cuda_check(cudaFree(src), "cudaFree");
        }
    }
    std::cout << "host copy one-way (1 B .. 3 MiB, both directions): " << (failures ? "FAIL" : "ok")
              << '\n';
    return failures;
}

// A pipelined call abandoned while open (its caller failed between begin_sum_f32 and
// finish_sum_f32, after rank 0 had reported part of its columns) leaves the exchange free: the next
// call on the same exchange opens and sums exactly. Abandoning without an open call does nothing.
int run_abandoned_case(const ExecutionContext& ec, ops::HostExchange& exchange,
                       const ops::PeerEvents& events) {
    using Payload = ops::HostExchange::Payload;
    {
        constexpr std::int32_t kColumns = 64;
        const std::size_t count         = static_cast<std::size_t>(kHidden) * kColumns;
        RankBuffers buffers(ec, kHidden, kColumns);
        buffers.upload(ec, make_partial(count, 313u), make_partial(count, 314u));
        synchronize_both(ec);
        exchange.abandon_sum_f32();
        if (!exchange.begin_sum_f32(buffers.partial_t, buffers.staging_t, &buffers.out_t,
                                    Payload::FP16, ec)) {
            std::cerr << "abandoned pipelined call: begin_sum_f32 refused an eager call\n";
            return 1;
        }
        exchange.columns_ready(0, 0, kColumns / 2);
        exchange.abandon_sum_f32();
        if (exchange.columns_done(0) != 0) {
            std::cerr << "abandoned pipelined call: the call is still open\n";
            return 1;
        }
        synchronize_both(ec);
    }
    return run_pipelined_case("pipelined fp16 [2560,64] after an abandoned call", kHidden, 64,
                              Payload::FP16, {{{32, 32}, {64}}}, 1, false, 315u, ec, exchange,
                              events);
}

int main(int argc, char** argv) {
    bool bench                  = false;
    bool bench_only             = false;
    bool require_direct_columns = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--bench") {
            bench = true;
        } else if (arg == "--bench-only") {
            bench_only = true;
        } else if (arg == "--require-direct-columns") {
            require_direct_columns = true;
        } else {
            std::cerr << "usage: " << argv[0]
                      << " [--bench | --bench-only | --require-direct-columns]\n";
            return 2;
        }
    }
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int device_count = 0;
    cuda_check(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    if (device_count < 2) {
        std::cout << "SKIP: cross-device collectives require two CUDA devices, found "
                  << device_count << '\n';
        return 77;
    }
    ExecutionContext ec({0, 1});
    int failures = 0;
    // DirectColumns construction requires the Engine-effective peer access fact: rejected on a
    // context that has not published it.
    bool direct_rejection_before_ok = true;
    if (!bench_only) {
        try {
            ExecutionContext no_peer({0, 1});
            ops::HostExchange rejected(no_peer, {}, 4096, /*read_by_kernel=*/false,
                                       ops::HostExchange::Route::DirectColumns);
            std::cerr << "direct columns: accepted without effective peer access\n";
            direct_rejection_before_ok = false;
        } catch (const std::invalid_argument&) {
        } catch (const std::exception& error) {
            std::cerr << "direct columns: wrong exception without peer access: " << error.what()
                      << '\n';
            direct_rejection_before_ok = false;
        }
        if (!direct_rejection_before_ok) { ++failures; }
    }
    ec.peer_access         = ops::enable_peer_access(ec);
    const bool peer_active = ec.peer_access;
    std::cout << "peer access: " << (peer_active ? "enabled" : "unavailable") << '\n';
    if (bench_only) {
        run_bench(ec);
        return 0;
    }
    const ops::PeerEvents events(ec);
    failures += run_eager_case("eager [2560]", kHidden, 1, 101u, true, ec, events);
    failures += run_eager_case("eager [2560,4]", kHidden, 4, 103u, true, ec, events);
    failures += run_eager_case("eager [2560,8] fp32 only", kHidden, 8, 105u, false, ec, events);
    failures += run_eager_case("eager [2560,48]", kHidden, 48, 107u, true, ec, events);
    failures += run_eager_case("eager [17,3]", 17, 3, 109u, true, ec, events);
    failures += run_eager_case("eager [1]", 1, 1, 111u, true, ec, events);
    failures += run_rejections(ec, events);
    failures += run_allgather_case("allgather halves staged [2048,64]", 2048, 64, 1, ec, events);

    // The Program's slot: [2560, K+1] FP32 at K = 3.
    ops::PeerMailbox mailbox(ec, static_cast<std::size_t>(kHidden) * 4 * 4);
    ops::PeerEvents mailbox_events(ec);
    mailbox_events.attach_mailbox(&mailbox);

    failures +=
        run_captured_case("captured staged [2560]", kHidden, 1, 5, false, ec, events, nullptr);
    failures += run_captured_case("captured mailbox [2560]", kHidden, 1, 5, true, ec,
                                  mailbox_events, &mailbox);
    failures += run_captured_case("captured mailbox [2560,4]", kHidden, 4, 5, true, ec,
                                  mailbox_events, &mailbox);
    failures += run_captured_case("captured mailbox [2560,3]", kHidden, 3, 3, true, ec,
                                  mailbox_events, &mailbox);
    failures += run_captured_case("captured mailbox [4,1] minimal", 4, 1, 3, true, ec,
                                  mailbox_events, &mailbox);
    failures += run_captured_case("captured oversized [2560,5] stays staged", kHidden, 5, 3, false,
                                  ec, mailbox_events, &mailbox);
    failures += run_captured_case("captured [5,1] unaligned stays staged", 5, 1, 3, false, ec,
                                  mailbox_events, &mailbox);
    failures += run_interleaved_case(ec, events, mailbox_events, mailbox);
    // The slot holds 40 KiB: the pair of 4 columns (24 + 12 KiB), one column whose BF16 operand
    // does not fill its last lane, and 6 columns that stay two exchanges past it.
    failures += run_pair_case("pair [3072,4] + [768,4]", 3072, 768, 4, true, 0, ec, events,
                              mailbox_events, mailbox);
    failures += run_pair_case("pair [3080,1] + [772,1]", 3080, 772, 1, true, 0, ec, events,
                              mailbox_events, mailbox);
    failures += run_pair_case("pair [3072,6] + [768,6] past the slot", 3072, 768, 6, false, 0, ec,
                              events, mailbox_events, mailbox);
    // With an L2 hint of up to four ranges, and of more (the eight-range launch).
    failures += run_pair_case("pair [3072,2] + [768,2], 3 ranges", 3072, 768, 2, true, 3, ec,
                              events, mailbox_events, mailbox);
    const std::int64_t wide_before = mailbox.wide_prefetch_launches();
    failures += run_pair_case("pair [3072,2] + [768,2], 6 ranges", 3072, 768, 2, true, 6, ec,
                              events, mailbox_events, mailbox);
    if (mailbox.wide_prefetch_launches() == wide_before) {
        std::cerr << "the pair with six ranges did not take the eight-range launch\n";
        ++failures;
    }
    failures += run_wide_pair_cases(ec, events);
    failures += run_wide_slots_apart(ec);

    // The receive legs as copies, then read by kernel (pairs without peer access; the same copies
    // with it).
    for (const bool by_kernel : {false, true}) {
        if (by_kernel) { std::cout << "host exchange cases again, read by kernel\n"; }
        // Eager exchanges through pinned host buffers sized for [2560,64] FP32 (lanes: 64 BF16
        // columns). 4 KiB chunks: many chunks per call.
        ops::HostExchange exchange(ec, exchange_capacity(kHidden * 64 * 4, kHidden * 64 * 2), 4096,
                                   by_kernel);
        ops::PeerEvents host_events(ec);
        host_events.attach_host_exchange(&exchange);
        failures += run_eager_case("host exchange [2560]", kHidden, 1, 201u, true, ec, host_events);
        failures +=
            run_eager_case("host exchange [2560,48]", kHidden, 48, 203u, true, ec, host_events);
        failures +=
            run_eager_case("host exchange [17,3] fp32 only", 17, 3, 205u, false, ec, host_events);
        failures += run_host_exchange_case("host exchange back to back [2560,64] x4", kHidden, 64,
                                           4, 207u, ec, host_events);
        failures += run_host_exchange_bf16_case("host exchange bf16 [2560,33] x3", kHidden, 33, 3,
                                                209u, ec, events, host_events);
        failures += run_split_lane_case("split lanes bf16 [2560,96] 32+64 x3 + sum", kHidden, 96,
                                        32, 3, 213u, ec, host_events);
        failures += run_split_f32_case("split lanes fp32 [2560,48] 16+32 x3", kHidden, 48, 16, 3,
                                       219u, ec, host_events);
        failures +=
            run_allgather_case("allgather halves [2048,64] x3", 2048, 64, 3, ec, host_events);
        failures += run_allgather_case("allgather halves [1,6]", 1, 6, 2, ec, host_events);
        if (ops::allreduce_sum_split_available(ec, events)) {
            std::cerr << "split all-reduce available without a host exchange\n";
            ++failures;
        }
        failures += run_capacity_case(ec, exchange, host_events, kHidden, 64);
        // A capture ignores the HostExchange: the staged nodes, as without it.
        failures += run_captured_case("captured with host exchange stays staged", kHidden, 1, 5,
                                      false, ec, host_events, nullptr);
        // Default chunk (8 MiB), a prefill-sized partial: [2560,1024] FP32 = 10 MiB, two chunks;
        // lanes of [2560,1024] BF16.
        ops::HostExchange wide(ec, exchange_capacity(kHidden * 1024 * 4, kHidden * 1024 * 2),
                               ops::HostExchange::kChunkBytes, by_kernel);
        ops::PeerEvents wide_events(ec);
        wide_events.attach_host_exchange(&wide);
        failures += run_host_exchange_case("host exchange 8 MiB chunks [2560,1024] x3", kHidden,
                                           1024, 3, 211u, ec, wide_events);
        // Prefill-sized halves: 5 MiB per lane, three 2 MiB chunks each.
        failures += run_split_lane_case("split lanes bf16 [2560,2048] 1024+1024 x2 + sum", kHidden,
                                        2048, 1024, 2, 215u, ec, wide_events);
        failures += run_split_receive_case("split lanes received [2560,1000] 384+616", kHidden,
                                           1000, 384, 217u, ec, wide_events, wide);
    }

    {
        // The split-phase sums on PeerLanes, issued as the overlapped prefill
        // issues them (run_split_lane_case). Next to a HostExchange (the Program's layout under
        // NINFER_TP_PEER_OVERLAP=force; the closing one-call sum takes the HostExchange) on every
        // pair: without P2P the lane copies are driver-staged and host-ordered (direct = false).
        // Alone (the Program's layout with P2P; the closing sum is the direct pull) only with
        // peer access. [5120,2048] 1024+1024 is the 27B's chunk-2048 prefill half.
        const bool p2p = ec.peer_access;
        ops::PeerLanes lanes(ec, p2p);
        // The closing one-call sums: [5120,2048] BF16 at most; the lanes stay unused.
        ops::HostExchange exchange(ec, exchange_capacity(std::size_t{5120} * 2048 * 2));
        ops::PeerEvents mixed(ec);
        mixed.attach_host_exchange(&exchange);
        mixed.attach_peer_lanes(&lanes);
        // One line per case (the other cases print only failures): the line users send us.
        const auto report = [](const std::string& label, int case_failures) {
            std::cout << label << ": " << (case_failures != 0 ? "FAIL" : "ok") << '\n';
            return case_failures;
        };
        const std::string staged = p2p ? "direct" : "driver-staged";
        failures += report("peer lanes selection (" + staged + ")",
                           run_peer_lane_selection(ec, mixed, lanes, exchange));
        for (const auto& [ne0, ne1, split, rounds, seed] :
             {std::array<int, 5>{kHidden, 96, 32, 3, 217},
              std::array<int, 5>{5120, 2048, 1024, 3, 219}}) {
            const std::string label = "peer lanes (" + staged + ") + host exchange bf16 [" +
                                      std::to_string(ne0) + "," + std::to_string(ne1) + "] " +
                                      std::to_string(split) + "+" + std::to_string(ne1 - split) +
                                      " x" + std::to_string(rounds) + " + sum";
            failures +=
                report(label, run_split_lane_case(label.c_str(), ne0, ne1, split, rounds,
                                                  static_cast<std::uint32_t>(seed), ec, mixed));
        }
        // PR #15 (tzolkincz) shapes: odd column counts (odd lane bytes, the pull and the residual
        // add unaligned) and tiny lanes; then a graph capture with the lanes attached stays on
        // the staged nodes (the lanes are eager only).
        for (const auto& [ne0, ne1, split, rounds, seed] :
             {std::array<int, 5>{kHidden, 101, 37, 2, 231}, std::array<int, 5>{17, 5, 2, 2, 233}}) {
            const std::string label = "peer lanes (" + staged + ") + host exchange bf16 [" +
                                      std::to_string(ne0) + "," + std::to_string(ne1) + "] " +
                                      std::to_string(split) + "+" + std::to_string(ne1 - split) +
                                      " x" + std::to_string(rounds) + " + sum";
            failures +=
                report(label, run_split_lane_case(label.c_str(), ne0, ne1, split, rounds,
                                                  static_cast<std::uint32_t>(seed), ec, mixed));
        }
        failures +=
            report("captured with peer lanes + host exchange stays staged",
                   run_captured_case("captured with peer lanes + host exchange stays staged",
                                     kHidden, 1, 5, false, ec, mixed, nullptr));
        if (p2p) {
            ops::PeerEvents direct(ec);
            direct.attach_peer_lanes(&lanes);
            // PR #15 (tzolkincz) direct-lane cases: odd and tiny lanes, one-call sums with only
            // the lanes attached (the plain peer pull), and a capture that stays staged.
            for (const auto& [ne0, ne1, split, rounds, seed] :
                 {std::array<int, 5>{kHidden, 101, 37, 2, 235},
                  std::array<int, 5>{17, 5, 2, 2, 237}}) {
                const std::string label = "peer lanes direct bf16 [" + std::to_string(ne0) + "," +
                                          std::to_string(ne1) + "] " + std::to_string(split) + "+" +
                                          std::to_string(ne1 - split) + " x" +
                                          std::to_string(rounds) + " + sum";
                failures += report(
                    label, run_split_lane_case(label.c_str(), ne0, ne1, split, rounds,
                                               static_cast<std::uint32_t>(seed), ec, direct));
            }
            failures += report("peer lanes direct: one-call [2560,48]",
                               run_eager_case("peer lanes direct: one-call [2560,48]", kHidden, 48,
                                              239u, true, ec, direct));
            failures += report("peer lanes direct: one-call [2560] fp32 only",
                               run_eager_case("peer lanes direct: one-call [2560] fp32 only",
                                              kHidden, 1, 241u, false, ec, direct));
            if (!ops::allreduce_sum_split_available(ec, direct)) {
                std::cerr << "split all-reduce unavailable with only peer lanes attached\n";
                ++failures;
            }
            failures += report("captured with peer lanes direct stays staged",
                               run_captured_case("captured with peer lanes direct stays staged",
                                                 kHidden, 1, 5, false, ec, direct, nullptr));
            for (const auto& [ne0, ne1, split, rounds, seed] :
                 {std::array<int, 5>{kHidden, 96, 32, 3, 221},
                  std::array<int, 5>{5120, 2048, 1024, 4, 223}}) {
                const std::string label = "peer lanes direct bf16 [" + std::to_string(ne0) + "," +
                                          std::to_string(ne1) + "] " + std::to_string(split) + "+" +
                                          std::to_string(ne1 - split) + " x" +
                                          std::to_string(rounds) + " + sum";
                failures += report(
                    label, run_split_lane_case(label.c_str(), ne0, ne1, split, rounds,
                                               static_cast<std::uint32_t>(seed), ec, direct));
            }
        } else {
            std::cout << "peer lanes direct: skipped (no peer access)\n";
        }
    }

    {
        // The pipelined prefill exchange, every payload, uneven per-rank groups, many 4 KiB
        // chunks per group, back to back, then a pull() through the same pinned buffers.
        using Payload = ops::HostExchange::Payload;
        // [2560,100] FP32 pulls at most (and narrower payloads).
        ops::HostExchange exchange(ec, exchange_capacity(kHidden * 100 * 4), 4096);
        ops::PeerEvents host_events(ec);
        host_events.attach_host_exchange(&exchange);
        failures += run_pipelined_case("pipelined fp16 [2560,96] groups 32+64 / 96 x2 + pull",
                                       kHidden, 96, Payload::FP16, {{{32, 64}, {96}}}, 2, true,
                                       301u, ec, exchange, host_events);
        failures += run_pipelined_case("pipelined fp16 [2560,100] groups 10+40+50 / 64+36 x3",
                                       kHidden, 100, Payload::FP16, {{{10, 40, 50}, {64, 36}}}, 3,
                                       false, 303u, ec, exchange, host_events);
        failures += run_pipelined_case("pipelined fp16 [2560,48] one group x2 + pull", kHidden, 48,
                                       Payload::FP16, {{{48}, {48}}}, 2, true, 305u, ec, exchange,
                                       host_events);
        failures +=
            run_pipelined_case("pipelined fp16 [17,5] empty group", 17, 5, Payload::FP16,
                               {{{0, 5}, {2, 3}}}, 1, false, 307u, ec, exchange, host_events);
        failures += run_pipelined_case("pipelined int8 [2560,100] groups 10+40+50 / 64+36 x3",
                                       kHidden, 100, Payload::INT8, {{{10, 40, 50}, {64, 36}}}, 3,
                                       false, 313u, ec, exchange, host_events);
        failures += run_pipelined_case("pipelined int8 [192,40] groups 7+33 / 40 x2 + pull", 192,
                                       40, Payload::INT8, {{{7, 33}, {40}}}, 2, true, 315u, ec,
                                       exchange, host_events);
        failures +=
            run_pipelined_case("pipelined int8 [17,5] falls back to fp16", 17, 5, Payload::INT8,
                               {{{0, 5}, {2, 3}}}, 1, false, 317u, ec, exchange, host_events);
        failures += run_pipelined_case("pipelined fp16 [2560,100] early combines 30+34, rest",
                                       kHidden, 100, Payload::FP16, {{{10, 40, 50}, {64, 36}}}, 3,
                                       false, 321u, ec, exchange, host_events, {30, 34});
        failures += run_pipelined_case("pipelined fp16 [2560,96] early combines of every column",
                                       kHidden, 96, Payload::FP16, {{{32, 64}, {96}}}, 2, true,
                                       323u, ec, exchange, host_events, {32, 0, 64});
        failures += run_pipelined_case("pipelined int8 [2560,100] early combines refused", kHidden,
                                       100, Payload::INT8, {{{10, 40, 50}, {64, 36}}}, 2, false,
                                       325u, ec, exchange, host_events, {50});
        failures += run_int8_special_case(ec, exchange);
        failures += run_abandoned_case(ec, exchange, host_events);
        // [2560,2048] payloads and [2560,1024] FP32 pulls: 10 MiB.
        ops::HostExchange wide(ec, exchange_capacity(kHidden * 2048 * 2));
        ops::PeerEvents wide_events(ec);
        wide_events.attach_host_exchange(&wide);
        failures += run_pipelined_case("pipelined fp16 8 MiB chunks [2560,1024] 512+512 / 1024",
                                       kHidden, 1024, Payload::FP16, {{{512, 512}, {1024}}}, 2,
                                       true, 309u, ec, wide, wide_events);
        failures += run_pipelined_case(
            "pipelined fp16 8 MiB chunks [2560,2048] 4x512 / 2048", kHidden, 2048, Payload::FP16,
            {{{512, 512, 512, 512}, {2048}}}, 2, false, 311u, ec, wide, wide_events);
        failures += run_pipelined_case(
            "pipelined int8 8 MiB chunks [2560,2048] 4x512 / 2048", kHidden, 2048, Payload::INT8,
            {{{512, 512, 512, 512}, {2048}}}, 2, false, 319u, ec, wide, wide_events);
    }

    {
        using Payload       = ops::HostExchange::Payload;
        int direct_failures = 0;
        bool direct_ran     = false;
        if (!peer_active) {
            if (require_direct_columns) {
                std::cerr << "FAIL: direct columns require effective peer access\n";
                ++direct_failures;
                direct_ran = true;
            } else {
                std::cout << "direct columns: skipped (no peer access)\n";
            }
        } else {
            direct_ran                  = true;
            const auto expect_rejection = [&](const char* what, const std::function<void()>& body) {
                try {
                    body();
                    std::cerr << "direct columns: " << what << " was accepted\n";
                    ++direct_failures;
                } catch (const std::invalid_argument&) {
                } catch (const std::exception& error) {
                    std::cerr << "direct columns: " << what << ": wrong exception " << error.what()
                              << '\n';
                    ++direct_failures;
                }
            };
            expect_rejection("nonzero call capacity", [&] {
                ops::HostExchange refused(ec, exchange_capacity(4096), 4096, false,
                                          ops::HostExchange::Route::DirectColumns);
            });
            expect_rejection("nonzero lane capacity", [&] {
                ops::HostExchange refused(ec, exchange_capacity(0, 4096), 4096, false,
                                          ops::HostExchange::Route::DirectColumns);
            });
            ops::HostExchange exchange(ec, {}, 4096, /*read_by_kernel=*/false,
                                       ops::HostExchange::Route::DirectColumns);
            ops::PeerEvents direct_events(ec);
            direct_events.attach_host_exchange(&exchange);
            if (exchange.capacity() != 0 || !exchange.direct_columns() ||
                exchange.payload() != Payload::FP16 || direct_events.host_exchange() != nullptr ||
                direct_events.prefill_exchange() != &exchange ||
                ops::eager_exchange(ec, direct_events) != nullptr) {
                std::cerr << "direct columns: incorrect direct column transport\n";
                ++direct_failures;
            }
            direct_failures += run_pipelined_case("direct columns fp16 [2048,64] groups 32+32",
                                                  2048, 64, Payload::FP16, {{{32, 32}, {32, 32}}},
                                                  1, false, 331u, ec, exchange, direct_events);
            ops::HostExchange pinned(ec, exchange_capacity(std::size_t{2048} * 64 * 4), 4096);
            ops::PeerEvents pinned_events(ec);
            pinned_events.attach_host_exchange(&pinned);
            direct_failures += run_pipelined_case(
                "direct columns pinned fp16 [2048,64] groups 32+32", 2048, 64, Payload::FP16,
                {{{32, 32}, {32, 32}}}, 1, false, 333u, ec, pinned, pinned_events);
        }
        if (direct_failures != 0) { failures += direct_failures; }
        if (direct_ran && direct_failures == 0 && direct_rejection_before_ok) {
            std::cout << "direct columns: qualified\n";
        }
    }

    {
        ops::HostExchange exchange(ec, exchange_capacity(std::size_t{3} << 20), 4096);
        ops::PeerEvents host_events(ec);
        host_events.attach_host_exchange(&exchange);
        failures += run_host_copy_case(ec, exchange, host_events);
    }

    // Packed Q3/Q4 qualification: pinned exercises the reference host path (kernel receive or
    // copy mode per NINFER_TP_XIN_KERNEL); direct requires the Engine-effective fact.
    {
        synchronize_both(ec);
        int matrix_failures = 0;
        bool pinned_ran     = false;
        std::cerr << "packed qualification pinned peer_access="
                  << (ec.peer_access ? "active" : "inactive") << '\n';
        const PackedMatrixResult pinned = run_packed_qualification_matrix(ec, Route::Pinned);
        pinned_ran                      = pinned.ran;
        matrix_failures += pinned.failures;
        synchronize_both(ec);
        const bool direct_active = ec.peer_access;
        std::cerr << "packed qualification direct activation="
                  << (direct_active ? "active" : "inactive") << '\n';
        bool direct_ran = false;
        if (direct_active) {
            const PackedMatrixResult direct_result =
                run_packed_qualification_matrix(ec, Route::DirectColumns);
            direct_ran = direct_result.ran;
            matrix_failures += direct_result.failures;
        } else if (require_direct_columns) {
            std::cerr << "FAIL: packed Q3/Q4 requires effective direct peer access\n";
            ++matrix_failures;
        } else {
            std::cout << "packed Q3/Q4 direct: skipped (no peer access)\n";
        }
        matrix_failures += run_direct_attachment_guards(ec, direct_active, require_direct_columns);
        failures += matrix_failures;
        if (pinned_ran && direct_ran && matrix_failures == 0 && direct_active) {
            std::cout << "packed Q3/Q4: qualified\n";
        }
    }

    if (bench) { run_bench(ec); }
    std::cout << (failures ? "FAIL" : "OK") << " allreduce_f32\n";
    return failures ? 1 : 0;
}
