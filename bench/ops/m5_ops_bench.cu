// Mistral 5 Nano Op budgets: every row times one public call as one CUDA Graph replay between
// two events with a cold L2, and prints the logical bytes B so the decode limit B / 684 GB/s + c
// can be recomputed with the measured launch floor c. Prefill rows that are held to a ratio print
// the reference measured in the same run.
#include "ninfer_bench_common.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/gdn_replay_records.h"
#include "core/layout.h"
#include "core/linear_attention_state.h"
#include "core/weight.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gated_delta_product.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_relu2.h"
#include "ninfer/ops/wide_residual.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <tuple>
#include <vector>

using namespace ninfer;
using namespace ninfer::bench;

namespace {

int g_warmup = 20;
int g_repeat = 200;

struct Context {
    cudaStream_t stream  = nullptr;
    int sms              = 0;
    L2FlushBuffer* flush = nullptr;
};

double time_call(const Context& c, const std::function<void(cudaStream_t)>& call) {
    TimedGraph graph;
    graph.capture(c.stream, call);
    return measure_cold_graph(graph, *c.flush, c.stream, g_warmup, g_repeat).median_us;
}

void row(const char* name, double us, double bytes, const char* limit) {
    std::printf("%-44s %10.3f us  B=%12.0f  B/684=%9.3f us  %s\n", name, us, bytes, bytes / 684.0e3,
                limit);
}

DeviceBuffer zeros(std::size_t bytes) { return make_zeros(bytes); }

// ---- wide residual -------------------------------------------------------------------------

void bench_wide_residual(const Context& c) {
    constexpr std::int32_t H = 3072;
    for (const std::int32_t T : {1, 4096}) {
        DeviceBuffer streams = make_f32(std::size_t{H} * 3 * T, 1, -1.0F, 1.0F);
        DeviceBuffer u0 = make_bf16(std::size_t{H} * T, 2), u1 = make_bf16(std::size_t{H} * T, 3);
        DeviceBuffer logits = make_f32(12, 4, -2.0F, 2.0F);
        DeviceBuffer w0 = make_bf16(H, 5, 0.5F, 1.5F), w1 = make_bf16(H, 6, 0.5F, 1.5F);
        DeviceBuffer o0 = zeros(std::size_t{H} * T * 2), o1 = zeros(std::size_t{H} * T * 2);
        auto* lg = static_cast<float*>(logits.p);
        Tensor ts(streams.p, DType::FP32, {H, 3, T});
        const Tensor tu0(u0.p, DType::BF16, {H, T}), tu1(u1.p, DType::BF16, {H, T});
        const Tensor wl(lg, DType::FP32, {3}), rl(lg + 3, DType::FP32, {3});
        const Tensor r0(lg + 6, DType::FP32, {3}), r1(lg + 9, DType::FP32, {3});
        const Tensor tw0(w0.p, DType::BF16, {H}), tw1(w1.p, DType::BF16, {H});
        Tensor to0(o0.p, DType::BF16, {H, T}), to1(o1.p, DType::BF16, {H, T});
        const std::array<ops::WideRead, 2> reads{ops::WideRead{r0, tw0, to0},
                                                 ops::WideRead{r1, tw1, to1}};
        const ops::WideWrite write{wl, rl};
        const double us    = time_call(c, [&](cudaStream_t s) {
            ops::wide_residual_step(ts, &tu0, &tu1, &write, reads, 1.0e-5F, s);
        });
        const double bytes = double(T) * (73728.0 + 6144.0 * 2 + 6144.0 * 2);
        row(T == 1 ? "wide_residual_step T=1 (2 in, 2 reads)"
                   : "wide_residual_step T=4096 (2 in, 2 reads)",
            us, bytes, T == 1 ? "budget 5.2 us" : "budget 590 us");
    }
}

// ---- gated delta product -------------------------------------------------------------------

struct GdpInputs {
    DeviceBuffer q, k, v, a, b, a_log, dt_bias;

    GdpInputs(std::int32_t H, std::int64_t columns)
        : q(make_bf16(std::size_t(128 * H * columns), 11)),
          k(make_bf16(std::size_t(384 * H * columns), 12)),
          v(make_bf16(std::size_t(192 * H * columns), 13)),
          a(make_bf16(std::size_t(H * columns), 14, -4.0F, 1.0F)),
          b(make_bf16(std::size_t(3 * H * columns), 15, -2.0F, 2.0F)),
          a_log(make_f32(std::size_t(H), 16, -1.0F, 1.0F)),
          dt_bias(make_f32(std::size_t(H), 17, -2.0F, 0.0F)) {}
};

void bench_gdp(const Context& c) {
    constexpr std::int32_t H = 12; // one TP2 rank
    const double state_bytes = 128.0 * 64 * H * 4;
    { // decode, one row, in place
        GdpInputs in(H, 1);
        DeviceBuffer states = make_f32(std::size_t(128 * 64 * H), 21, -0.1F, 0.1F);
        DeviceBuffer slots = zeros(4), out = zeros(std::size_t(64 * H) * 2);
        Tensor ts(states.p, DType::FP32, {128, 64, H, 1});
        const Tensor sel(slots.p, DType::I32, {1});
        Tensor to(out.p, DType::BF16, {64, H, 1});
        const double us = time_call(c, [&](cudaStream_t s) {
            ops::gated_delta_product_batch_update(
                Tensor(in.q.p, DType::BF16, {128, H, 1}),
                Tensor(in.k.p, DType::BF16, {128, 3, H, 1}),
                Tensor(in.v.p, DType::BF16, {64, 3, H, 1}), Tensor(in.a.p, DType::BF16, {H, 1}),
                Tensor(in.b.p, DType::BF16, {3, H, 1}), Tensor(in.a_log.p, DType::FP32, {H}),
                Tensor(in.dt_bias.p, DType::FP32, {H}), ts, sel, sel, to, s);
        });
        row("gdp batch_update H=12 B=1", us, 2 * state_bytes, "budget 6.2 us");
    }
    { // verification, W = 4, one row
        constexpr std::int32_t W = 4;
        GdpInputs in(H, W);
        DeviceBuffer states = make_f32(std::size_t(128 * 64 * H), 22, -0.1F, 0.1F);
        DeviceBuffer slots = zeros(4), out = zeros(std::size_t(64 * H * W) * 2);
        DeviceBuffer key   = zeros(std::size_t(384 * H * W) * 2),
                     value = zeros(std::size_t(192 * H * W) * 2),
                     gate  = zeros(std::size_t(6 * H * W) * 4);
        const Tensor ts(states.p, DType::FP32, {128, 64, H, 1});
        const Tensor sel(slots.p, DType::I32, {1});
        Tensor tk(key.p, DType::BF16, {128, 3 * H, W, 1}),
            tv(value.p, DType::BF16, {64, 3 * H, W, 1});
        Tensor tg(gate.p, DType::FP32, {2, 3 * H, W, 1}), to(out.p, DType::BF16, {64, H, W, 1});
        const double us = time_call(c, [&](cudaStream_t s) {
            ops::gated_delta_product_replay_record(
                Tensor(in.q.p, DType::BF16, {128, H, W, 1}),
                Tensor(in.k.p, DType::BF16, {384, H, W, 1}),
                Tensor(in.v.p, DType::BF16, {192, H, W, 1}), Tensor(in.a.p, DType::BF16, {H, W, 1}),
                Tensor(in.b.p, DType::BF16, {3, H, W, 1}), Tensor(in.a_log.p, DType::FP32, {H}),
                Tensor(in.dt_bias.p, DType::FP32, {H}), ts, Tensor(), sel, tk, tv, tg, to, s);
        });
        row("gdp replay_record H=12 W=4 B=1", us, state_bytes + W * 2.0 * (704.0 * H * 2),
            "budget 5.7 us");
    }
    { // fold of 32 layers, one row, W = 4
        constexpr std::int32_t L = 32, W = 4, C = 704 * H;
        LayoutBuilder rb;
        const GdnReplayRecordLayout rl = plan_gdn_replay_records(rb, {.layers          = L,
                                                                      .record_capacity = 1,
                                                                      .width           = W,
                                                                      .conv_channels   = C,
                                                                      .qk_heads        = 3 * H,
                                                                      .value_heads     = 3 * H,
                                                                      .key_dim         = 128,
                                                                      .value_dim       = 64});
        DeviceBuffer rs                = make_bf16(rb.finish(256) / 2, 31);
        const GdnReplayRecords records({rs.p, rs.bytes}, rl);
        LayoutBuilder sb;
        const LinearAttentionStatePoolLayout sl =
            plan_linear_attention_state_pool(sb, {.layers         = L,
                                                  .conv_channels  = C,
                                                  .conv_width     = 3,
                                                  .value_heads    = H,
                                                  .value_head_dim = 64,
                                                  .key_head_dim   = 128,
                                                  .slot_count     = 2,
                                                  .conv_dtype     = DType::BF16});
        DeviceBuffer ss = zeros(sb.finish(256));
        // Gate records: small finite gates and betas.
        CUDA_CHECK(cudaMemset(records.gate.data, 0, records.gate.bytes()));
        LinearAttentionStatePool pool({ss.p, ss.bytes}, sl);
        const ops::GdpReplayFoldPlan plan(records, pool.all_layers_view());
        const std::array<ops::GdnReplayFoldRow, 1> rows{ops::GdnReplayFoldRow{0, 1, W}};
        const double us = time_call(c, [&](cudaStream_t s) { plan.execute(rows, s); });
        row("gdp fold 32 layers, 1 row, commit 4", us,
            L * (2 * state_bytes + W * 704.0 * H * 2 + 6.0 * C), "budget 45 us");
    }
    { // output gate norm and conv at decode
        DeviceBuffer o = make_bf16(std::size_t(64 * H), 41), z = make_bf16(std::size_t(64 * H), 42);
        DeviceBuffer w = make_bf16(std::size_t(64 * H), 43, 0.5F, 1.5F),
                     y = zeros(std::size_t(64 * H) * 2);
        Tensor ty(y.p, DType::BF16, {64 * H, 1});
        const double us = time_call(c, [&](cudaStream_t s) {
            ops::gdp_output_gate_norm(Tensor(o.p, DType::BF16, {64, H, 1}),
                                      Tensor(z.p, DType::BF16, {64, H, 1}),
                                      Tensor(w.p, DType::BF16, {64 * H}), 1.0e-5F, ty, s);
        });
        row("gdp_output_gate_norm H=12 T=1", us, 4.0 * 64 * H * 2, "budget 5.1 us");
    }
    for (const std::int32_t W : {1, 4096}) {
        constexpr std::int32_t C = 704 * H;
        DeviceBuffer x = make_bf16(std::size_t(C) * W, 51), w = make_bf16(std::size_t(C) * 4, 52);
        DeviceBuffer st = make_bf16(std::size_t(C) * 3, 53), sel = zeros(4);
        DeviceBuffer q = zeros(std::size_t(128 * H) * W * 2),
                     k = zeros(std::size_t(384 * H) * W * 2),
                     v = zeros(std::size_t(192 * H) * W * 2);
        Tensor tst(st.p, DType::BF16, {C, 3, 1});
        const Tensor tsel(sel.p, DType::I32, {1});
        Tensor tq(q.p, DType::BF16, {128 * H, W, 1}), tk(k.p, DType::BF16, {384 * H, W, 1}),
            tv(v.p, DType::BF16, {192 * H, W, 1});
        const double us = time_call(c, [&](cudaStream_t s) {
            ops::gdp_conv_silu(Tensor(x.p, DType::BF16, {C, W, 1}),
                               Tensor(w.p, DType::BF16, {C, 4}), tst, tsel, tsel, true, nullptr, tq,
                               tk, tv, s);
        });
        row(W == 1 ? "gdp_conv_silu H=12 W=1 commit" : "gdp_conv_silu H=12 W=4096 commit", us,
            4.0 * C * W + 2.0 * 6 * C + 8.0 * C, "budget B/684 + c");
    }
    { // prefill T = 4096: native, the composite (3T GDN sub-steps, v padded), GDN 12/12
        constexpr std::int64_t T = 4096;
        GdpInputs in(H, T);
        DeviceBuffer state   = make_f32(std::size_t(128 * 64 * H), 61, -0.1F, 0.1F);
        DeviceBuffer out     = zeros(std::size_t(64 * H * T) * 2);
        const std::size_t ws = ops::gated_delta_product_workspace_bytes(H, T, T);
        DeviceBuffer scratch(std::max<std::size_t>(ws, 256));
        WorkspaceArena arena(DeviceSpan{scratch.p, scratch.bytes});
        const Tensor si(state.p, DType::FP32, {128, 64, H});
        Tensor so(state.p, DType::FP32, {128, 64, H});
        Tensor to(out.p, DType::BF16, {64, H, std::int32_t(T)});
        const auto Ti       = std::int32_t(T);
        const double native = time_call(c, [&](cudaStream_t s) {
            ops::gated_delta_product(
                Tensor(in.q.p, DType::BF16, {128, H, Ti}),
                Tensor(in.k.p, DType::BF16, {128, 3, H, Ti}),
                Tensor(in.v.p, DType::BF16, {64, 3, H, Ti}), Tensor(in.a.p, DType::BF16, {H, Ti}),
                Tensor(in.b.p, DType::BF16, {3, H, Ti}), Tensor(in.a_log.p, DType::FP32, {H}),
                Tensor(in.dt_bias.p, DType::FP32, {H}), arena, si, so, to, {s, c.sms});
        });
        const auto gdn      = [&](std::int32_t tokens) {
            DeviceBuffer q    = make_bf16(std::size_t(128 * H) * tokens, 71);
            DeviceBuffer k    = make_bf16(std::size_t(128 * H) * tokens, 72);
            DeviceBuffer v    = make_bf16(std::size_t(128 * H) * tokens, 73);
            DeviceBuffer g    = make_f32(std::size_t(H) * tokens, 74, -0.5F, 0.0F);
            DeviceBuffer beta = make_f32(std::size_t(H) * tokens, 75, 0.0F, 1.0F);
            DeviceBuffer st   = make_f32(std::size_t(128 * 128 * H), 76, -0.1F, 0.1F);
            DeviceBuffer o    = zeros(std::size_t(128 * H) * tokens * 2);
            const std::size_t bytes =
                ops::gated_delta_net_workspace_capacity_bytes(H, H, tokens, tokens);
            DeviceBuffer sc(std::max<std::size_t>(bytes, 256));
            WorkspaceArena wa(DeviceSpan{sc.p, sc.bytes});
            Tensor tst(st.p, DType::FP32, {128, 128, H});
            Tensor tout(o.p, DType::BF16, {128, H, tokens});
            return time_call(c, [&](cudaStream_t s) {
                ops::gated_delta_net(Tensor(q.p, DType::BF16, {128, H, tokens}),
                                          Tensor(k.p, DType::BF16, {128, H, tokens}),
                                          Tensor(v.p, DType::BF16, {128, H, tokens}),
                                          Tensor(g.p, DType::FP32, {H, tokens}),
                                          Tensor(beta.p, DType::FP32, {H, tokens}),
                                          1.0F / std::sqrt(128.0F), true, wa, tst, tout, {s, c.sms});
            });
        };
        const double composite = gdn(3 * Ti), gdn12 = gdn(Ti);
        row("gdp prefill H=12 T=4096 (native)", native, 0, "");
        row("  composite: gated_delta_net 12/12, 3T, v 128", composite, 0, "native <= 0.5x");
        row("  gated_delta_net 12/12, T", gdn12, 0, "native <= 1.5x");
        std::printf("  ratios: native/composite = %.3f, native/gdn12 = %.3f\n", native / composite,
                    native / gdn12);
    }
}

// ---- linear_relu2 --------------------------------------------------------------------------

struct Mxfp8 {
    DeviceBuffer payload;
    Weight w;

    Mxfp8(std::int32_t n, std::int32_t k)
        : payload(std::size_t(n) * k + std::size_t(n) * (k / 32) + 256) {
        std::vector<std::uint8_t> host(payload.bytes);
        std::mt19937 rng(7);
        const std::size_t codes = std::size_t(n) * k, scale_offset = (codes + 255) / 256 * 256;
        for (std::size_t i = 0; i < codes; ++i) {
            host[i] = static_cast<std::uint8_t>(rng() & 0x7e);
        }
        for (std::size_t i = scale_offset; i < host.size(); ++i) { host[i] = 118; }
        payload.copy_from_host(host.data(), host.size());
        const auto* base = static_cast<const std::uint8_t*>(payload.p);
        w.payload        = payload.p;
        w.payload_bytes  = payload.bytes;
        w.qtype          = QType::MXFP8_E4M3FN_G32_UE8M0;
        w.layout         = QuantLayout::BlockScaleK32;
        w.ndim           = 2;
        w.n = w.shape[0] = w.padded_shape[0] = n;
        w.k = w.shape[1] = w.padded_shape[1] = k;
        w.qdata                              = base;
        w.scales                             = base + scale_offset;
        w.group_size = w.group = 32;
        w.scale_dtype          = DType::U8;
        w.scale_ne[0]          = k / 32;
        w.scale_ne[1]          = n;
        w.scale_nb[0]          = 1;
        w.scale_nb[1]          = k / 32;
        w.scale_nb[2] = w.scale_nb[3] = std::int64_t(k / 32) * n;
    }
};

void bench_linear_relu2(const Context& c) {
    for (const auto& [n, k, name] :
         std::array<std::tuple<std::int32_t, std::int32_t, const char*>, 2>{
             {{2048, 3072, "shared up TP2"}, {6144, 3072, "dense up TP2"}}}) {
        Mxfp8 weight(n, k);
        for (const std::int32_t t : {1, 4096}) {
            DeviceBuffer x = make_bf16(std::size_t(k) * t, 81), out = zeros(std::size_t(n) * t * 2);
            const Tensor tx(x.p, DType::BF16, {k, t});
            Tensor to(out.p, DType::BF16, {n, t});
            const std::size_t bytes =
                std::max(ops::linear_relu2_workspace_bytes(n, k, t, t),
                         ops::linear_workspace_capacity_bytes(weight.w.qtype, n, k,
                                                              ops::LinearPolicy::A16Only, t, t));
            DeviceBuffer sc(std::max<std::size_t>(bytes, 256));
            WorkspaceArena wa(DeviceSpan{sc.p, sc.bytes});
            const double relu2 =
                time_call(c, [&](cudaStream_t s) { ops::linear_relu2(tx, weight.w, to, wa, s); });
            const double linear = time_call(c, [&](cudaStream_t s) {
                ops::linear(tx, weight.w, to, ops::LinearPolicy::A16Only, wa, s);
            });
            const std::string label =
                std::string("linear_relu2 ") + name + " T=" + std::to_string(t);
            row(label.c_str(), relu2, double(n) * k * 33 / 32 + 2.0 * (k + n) * t,
                t == 1 ? (n == 2048 ? "budget 14.5 us" : "budget B/684 + c") : "<= 1.05x linear");
            row("  ops::linear same shape and T", linear, 0, "");
        }
    }
}

// ---- decode in a chain (the decode budget rule) -----------------------------------------------
// N calls of the same Op in one CUDA Graph (the decode Ops launch as programmatic dependents), each
// on its own copy of what differs per layer in the model (weights, recurrent and convolution
// state, records); buffers the model shares between layers (residual streams, activations) are
// shared. The graph runs after an L2 flush; the row is the graph time divided by N.

int g_chain = 64;

double time_chain(const Context& c, const std::function<void(cudaStream_t, int)>& call) {
    TimedGraph graph;
    graph.capture(c.stream, [&](cudaStream_t s) {
        for (int i = 0; i < g_chain; ++i) { call(s, i); }
    });
    return measure_cold_graph(graph, *c.flush, c.stream, g_warmup, g_repeat).median_us / g_chain;
}

void chain_row(const char* name, double us, double bytes) {
    std::printf("chain %-38s %10.3f us  B=%12.0f  limit B/684+0.40=%9.3f us  %s\n", name, us, bytes,
                bytes / 684.0e3 + 0.40, us <= bytes / 684.0e3 + 0.40 ? "PASS" : "FAIL");
}

std::vector<DeviceBuffer> copies(std::size_t elements, std::uint64_t seed, bool f32, float lo,
                                 float hi) {
    std::vector<DeviceBuffer> out;
    for (int i = 0; i < g_chain; ++i) {
        out.push_back(f32 ? make_f32(elements, seed + i, lo, hi)
                          : make_bf16(elements, seed + i, lo, hi));
    }
    return out;
}

void chain_wide_residual(const Context& c) {
    constexpr std::int32_t H = 3072;
    DeviceBuffer streams     = make_f32(std::size_t{H} * 3, 101, -1.0F, 1.0F);
    DeviceBuffer u0 = make_bf16(H, 102), u1 = make_bf16(H, 103);
    DeviceBuffer o0 = zeros(std::size_t{H} * 2), o1 = zeros(std::size_t{H} * 2);
    const std::vector<DeviceBuffer> logits = copies(12, 110, true, -2.0F, 2.0F);
    const std::vector<DeviceBuffer> w0     = copies(H, 300, false, 0.5F, 1.5F);
    const std::vector<DeviceBuffer> w1     = copies(H, 500, false, 0.5F, 1.5F);
    Tensor ts(streams.p, DType::FP32, {H, 3, 1});
    const Tensor tu0(u0.p, DType::BF16, {H, 1}), tu1(u1.p, DType::BF16, {H, 1});
    Tensor to0(o0.p, DType::BF16, {H, 1}), to1(o1.p, DType::BF16, {H, 1});
    const double us = time_chain(c, [&](cudaStream_t s, int i) {
        auto* lg = static_cast<float*>(logits[i].p);
        const Tensor wl(lg, DType::FP32, {3}), rl(lg + 3, DType::FP32, {3});
        const Tensor r0(lg + 6, DType::FP32, {3}), r1(lg + 9, DType::FP32, {3});
        const Tensor tw0(w0[i].p, DType::BF16, {H}), tw1(w1[i].p, DType::BF16, {H});
        const std::array<ops::WideRead, 2> reads{ops::WideRead{r0, tw0, to0},
                                                 ops::WideRead{r1, tw1, to1}};
        const ops::WideWrite write{wl, rl};
        ops::wide_residual_step(ts, &tu0, &tu1, &write, reads, 1.0e-5F, s);
    });
    chain_row("wide_residual_step T=1 (2 in, 2 reads)", us, 73728.0 + 6144.0 * 4);
}

void chain_gdp(const Context& c) {
    constexpr std::int32_t H = 12, C = 704 * H;
    const double state_bytes = 128.0 * 64 * H * 4;
    GdpInputs in(H, 4);
    const std::vector<DeviceBuffer> states =
        copies(std::size_t(128 * 64 * H), 1000, true, -0.1F, 0.1F);
    const std::vector<DeviceBuffer> a_log   = copies(H, 1100, true, -1.0F, 1.0F);
    const std::vector<DeviceBuffer> dt_bias = copies(H, 1200, true, -2.0F, 0.0F);
    DeviceBuffer slots = zeros(4), out = zeros(std::size_t(64 * H * 4) * 2);
    const Tensor sel(slots.p, DType::I32, {1});
    {
        Tensor to(out.p, DType::BF16, {64, H, 1});
        const double us = time_chain(c, [&](cudaStream_t s, int i) {
            Tensor ts(states[i].p, DType::FP32, {128, 64, H, 1});
            ops::gated_delta_product_batch_update(
                Tensor(in.q.p, DType::BF16, {128, H, 1}),
                Tensor(in.k.p, DType::BF16, {128, 3, H, 1}),
                Tensor(in.v.p, DType::BF16, {64, 3, H, 1}), Tensor(in.a.p, DType::BF16, {H, 1}),
                Tensor(in.b.p, DType::BF16, {3, H, 1}), Tensor(a_log[i].p, DType::FP32, {H}),
                Tensor(dt_bias[i].p, DType::FP32, {H}), ts, sel, sel, to, s);
        });
        chain_row("gdp batch_update H=12 B=1", us, 2 * state_bytes);
    }
    {
        constexpr std::int32_t W = 4;
        std::vector<DeviceBuffer> key, value, gate;
        for (int i = 0; i < g_chain; ++i) {
            key.push_back(zeros(std::size_t(384 * H * W) * 2));
            value.push_back(zeros(std::size_t(192 * H * W) * 2));
            gate.push_back(zeros(std::size_t(6 * H * W) * 4));
        }
        Tensor to(out.p, DType::BF16, {64, H, W, 1});
        const double us = time_chain(c, [&](cudaStream_t s, int i) {
            Tensor tk(key[i].p, DType::BF16, {128, 3 * H, W, 1});
            Tensor tv(value[i].p, DType::BF16, {64, 3 * H, W, 1});
            Tensor tg(gate[i].p, DType::FP32, {2, 3 * H, W, 1});
            ops::gated_delta_product_replay_record(
                Tensor(in.q.p, DType::BF16, {128, H, W, 1}),
                Tensor(in.k.p, DType::BF16, {384, H, W, 1}),
                Tensor(in.v.p, DType::BF16, {192, H, W, 1}), Tensor(in.a.p, DType::BF16, {H, W, 1}),
                Tensor(in.b.p, DType::BF16, {3, H, W, 1}), Tensor(a_log[i].p, DType::FP32, {H}),
                Tensor(dt_bias[i].p, DType::FP32, {H}),
                Tensor(states[i].p, DType::FP32, {128, 64, H, 1}), Tensor(), sel, tk, tv, tg, to,
                s);
        });
        chain_row("gdp replay_record H=12 W=4 B=1", us,
                  state_bytes + W * (576.0 * H * 2 + 24.0 * H + 64.0 * H * 2 + 704.0 * H * 2));
    }
    {
        const std::vector<DeviceBuffer> w = copies(std::size_t(64 * H), 1300, false, 0.5F, 1.5F);
        DeviceBuffer o                    = make_bf16(std::size_t(64 * H), 1401),
                     z                    = make_bf16(std::size_t(64 * H), 1402);
        DeviceBuffer y                    = zeros(std::size_t(64 * H) * 2);
        Tensor ty(y.p, DType::BF16, {64 * H, 1});
        const double us = time_chain(c, [&](cudaStream_t s, int i) {
            ops::gdp_output_gate_norm(Tensor(o.p, DType::BF16, {64, H, 1}),
                                      Tensor(z.p, DType::BF16, {64, H, 1}),
                                      Tensor(w[i].p, DType::BF16, {64 * H}), 1.0e-5F, ty, s);
        });
        chain_row("gdp_output_gate_norm H=12 T=1", us, 4.0 * 64 * H * 2);
    }
    {
        const std::vector<DeviceBuffer> w  = copies(std::size_t(C) * 4, 1500, false, -0.5F, 0.5F);
        const std::vector<DeviceBuffer> st = copies(std::size_t(C) * 3, 1700, false, -0.5F, 0.5F);
        DeviceBuffer x                     = make_bf16(std::size_t(C), 1901);
        DeviceBuffer q = zeros(std::size_t(128 * H) * 2), k = zeros(std::size_t(384 * H) * 2),
                     v = zeros(std::size_t(192 * H) * 2);
        Tensor tq(q.p, DType::BF16, {128 * H, 1, 1}), tk(k.p, DType::BF16, {384 * H, 1, 1}),
            tv(v.p, DType::BF16, {192 * H, 1, 1});
        const double us = time_chain(c, [&](cudaStream_t s, int i) {
            Tensor tst(st[i].p, DType::BF16, {C, 3, 1});
            ops::gdp_conv_silu(Tensor(x.p, DType::BF16, {C, 1, 1}),
                               Tensor(w[i].p, DType::BF16, {C, 4}), tst, sel, sel, true, nullptr,
                               tq, tk, tv, s);
        });
        chain_row("gdp_conv_silu H=12 W=1 commit", us, 4.0 * C + 8.0 * C + 12.0 * C);
    }
}

void chain_linear_relu2(const Context& c) {
    for (const auto& [n, k, name] :
         std::array<std::tuple<std::int32_t, std::int32_t, const char*>, 2>{
             {{2048, 3072, "linear_relu2 shared up TP2 T=1"},
              {6144, 3072, "linear_relu2 dense up TP2 T=1"}}}) {
        const Mxfp8 source(n, k);
        std::vector<DeviceBuffer> payload;
        std::vector<Weight> weights;
        for (int i = 0; i < g_chain; ++i) {
            payload.emplace_back(source.payload.bytes);
            CUDA_CHECK(cudaMemcpy(payload.back().p, source.payload.p, source.payload.bytes,
                                  cudaMemcpyDeviceToDevice));
            Weight w          = source.w;
            const auto offset = static_cast<const std::uint8_t*>(payload.back().p) -
                                static_cast<const std::uint8_t*>(source.payload.p);
            w.payload = payload.back().p;
            w.qdata   = static_cast<const std::uint8_t*>(source.w.qdata) + offset;
            w.scales  = static_cast<const std::uint8_t*>(source.w.scales) + offset;
            weights.push_back(w);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        DeviceBuffer x = make_bf16(std::size_t(k), 2001), out = zeros(std::size_t(n) * 2);
        const Tensor tx(x.p, DType::BF16, {k, 1});
        Tensor to(out.p, DType::BF16, {n, 1});
        DeviceBuffer sc(256);
        WorkspaceArena wa(DeviceSpan{sc.p, sc.bytes});
        const double relu2 = time_chain(
            c, [&](cudaStream_t s, int i) { ops::linear_relu2(tx, weights[i], to, wa, s); });
        const double linear = time_chain(c, [&](cudaStream_t s, int i) {
            ops::linear(tx, weights[i], to, ops::LinearPolicy::A16Only, wa, s);
        });
        chain_row(name, relu2, double(n) * k * 33 / 32 + 2.0 * (k + n));
        chain_row("  ops::linear same shape", linear, double(n) * k * 33 / 32 + 2.0 * (k + n));
    }
}

// One GDP layer of decode without its projections: conv, recurrence, gate norm as 3 launches, or
// gdp_decode_layer as 1; every layer has its own conv weights and history, recurrent state and
// parameters, activations are shared as in the model.
void chain_gdp_layer(const Context& c) {
    constexpr std::int32_t H = 12, C = 704 * H;
    const std::vector<DeviceBuffer> conv_w  = copies(std::size_t(C) * 4, 3000, false, -0.5F, 0.5F);
    const std::vector<DeviceBuffer> conv_st = copies(std::size_t(C) * 3, 3200, false, -0.5F, 0.5F);
    const std::vector<DeviceBuffer> states =
        copies(std::size_t(128 * 64 * H), 3400, true, -0.1F, 0.1F);
    const std::vector<DeviceBuffer> a_log   = copies(H, 3600, true, -1.0F, 1.0F);
    const std::vector<DeviceBuffer> dt_bias = copies(H, 3800, true, -2.0F, 0.0F);
    const std::vector<DeviceBuffer> norm    = copies(std::size_t(64 * H), 4000, false, 0.5F, 1.5F);
    DeviceBuffer x = make_bf16(std::size_t(C), 4201), a = make_bf16(H, 4202, -4.0F, 1.0F),
                 b = make_bf16(std::size_t(3 * H), 4203, -2.0F, 2.0F),
                 z = make_bf16(std::size_t(64 * H), 4204);
    DeviceBuffer q = zeros(std::size_t(128 * H) * 2), k = zeros(std::size_t(384 * H) * 2),
                 v = zeros(std::size_t(192 * H) * 2), o = zeros(std::size_t(64 * H) * 2),
                 y = zeros(std::size_t(64 * H) * 2), slots = zeros(4);
    const Tensor sel(slots.p, DType::I32, {1});
    Tensor tq(q.p, DType::BF16, {128 * H, 1, 1}), tk(k.p, DType::BF16, {384 * H, 1, 1}),
        tv(v.p, DType::BF16, {192 * H, 1, 1}), to(o.p, DType::BF16, {64, H, 1});
    Tensor ty(y.p, DType::BF16, {64 * H, 1}), ty3(y.p, DType::BF16, {64 * H, 1, 1});
    const double composed = time_chain(c, [&](cudaStream_t s, int i) {
        Tensor cst(conv_st[i].p, DType::BF16, {C, 3, 1});
        Tensor st(states[i].p, DType::FP32, {128, 64, H, 1});
        ops::gdp_conv_silu(Tensor(x.p, DType::BF16, {C, 1, 1}),
                           Tensor(conv_w[i].p, DType::BF16, {C, 4}), cst, sel, sel, true, nullptr,
                           tq, tk, tv, s);
        ops::gated_delta_product_batch_update(
            Tensor(q.p, DType::BF16, {128, H, 1}), Tensor(k.p, DType::BF16, {128, 3, H, 1}),
            Tensor(v.p, DType::BF16, {64, 3, H, 1}), Tensor(a.p, DType::BF16, {H, 1}),
            Tensor(b.p, DType::BF16, {3, H, 1}), Tensor(a_log[i].p, DType::FP32, {H}),
            Tensor(dt_bias[i].p, DType::FP32, {H}), st, sel, sel, to, s);
        ops::gdp_output_gate_norm(to, Tensor(z.p, DType::BF16, {64, H, 1}),
                                  Tensor(norm[i].p, DType::BF16, {64 * H}), 1.0e-5F, ty, s);
    });
    const double fused    = time_chain(c, [&](cudaStream_t s, int i) {
        Tensor cst(conv_st[i].p, DType::BF16, {C, 3, 1});
        Tensor st(states[i].p, DType::FP32, {128, 64, H, 1});
        ops::gdp_decode_layer(
            Tensor(x.p, DType::BF16, {C, 1, 1}), Tensor(conv_w[i].p, DType::BF16, {C, 4}), cst,
            Tensor(a.p, DType::BF16, {H, 1, 1}), Tensor(b.p, DType::BF16, {3, H, 1, 1}),
            Tensor(z.p, DType::BF16, {64 * H, 1, 1}), Tensor(a_log[i].p, DType::FP32, {H}),
            Tensor(dt_bias[i].p, DType::FP32, {H}), Tensor(norm[i].p, DType::BF16, {64 * H}),
            1.0e-5F, st, sel, sel, Tensor(), nullptr, ty3, s);
    });
    const double bytes    = 2.0 * 128 * 64 * H * 4 + 24.0 * C + 3.0 * 64 * H * 2;
    std::printf("layer gdp decode H=12 B=1, 3 kernels (conv, batch_update, gate norm) %10.3f us\n",
                composed);
    std::printf("layer gdp decode H=12 B=1, 1 kernel (gdp_decode_layer)              %10.3f us"
                "  B/684=%7.3f us\n",
                fused, bytes / 684.0e3);
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string arg = argv[i];
        if (arg == "--repeat") { g_repeat = std::atoi(argv[i + 1]); }
        if (arg == "--warmup") { g_warmup = std::atoi(argv[i + 1]); }
        if (arg == "--chain") { g_chain = std::atoi(argv[i + 1]); }
    }
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDeviceProperties(&props, device));
    Context c;
    CUDA_CHECK(cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking));
    c.sms = props.multiProcessorCount;
    L2FlushBuffer flush(std::size_t{256} << 20);
    c.flush = &flush;
    std::printf("device %s, %d SMs, cold L2 graph replay, warmup %d, repeat %d (median)\n",
                props.name, c.sms, g_warmup, g_repeat);
    bench_wide_residual(c);
    bench_gdp(c);
    bench_linear_relu2(c);
    std::printf("decode chains of %d calls (time per call)\n", g_chain);
    chain_wide_residual(c);
    chain_gdp(c);
    chain_linear_relu2(c);
    chain_gdp_layer(c);
    CUDA_CHECK(cudaStreamDestroy(c.stream));
    return 0;
}
