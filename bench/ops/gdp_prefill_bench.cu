// gated_delta_product prefill routes: every row times one call as one CUDA Graph replay between two
// events with a cold L2 (as m5_ops_bench). Rows: the chunked route at T = 4096 (the launch rule, 1,
// 2, 4 and 8 pieces, the wide stripe, the packet kernel alone) with the two budget references
// measured in the same run (the composite, 3T gated_delta_net sub-steps with v padded to 128, and
// gated_delta_net 12/12 at T), then recurrent against chunked at short widths, for the route
// threshold.
#include "ninfer_bench_common.h"

#include "core/arena.h"
#include "core/device.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gated_delta_product.h"
#include "ops/gated_delta_product/chunked/common.cuh"
#include "ops/gated_delta_product/chunked/launch.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>

using namespace ninfer;
using namespace ninfer::bench;

namespace {

namespace chunked = ops::detail::gated_delta_product::chunked;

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

// One GDP prefill problem (inputs of the m5_ops_bench fixture) and its public call.
struct Problem {
    std::int32_t H, T;
    DeviceBuffer q, k, v, a, b, a_log, dt_bias, state, out, scratch;

    Problem(std::int32_t heads, std::int32_t tokens)
        : H(heads), T(tokens), q(make_bf16(std::size_t(128) * H * T, 11)),
          k(make_bf16(std::size_t(384) * H * T, 12)), v(make_bf16(std::size_t(192) * H * T, 13)),
          a(make_bf16(std::size_t(H) * T, 14, -4.0F, 1.0F)),
          b(make_bf16(std::size_t(3) * H * T, 15, -2.0F, 2.0F)),
          a_log(make_f32(std::size_t(H), 16, -1.0F, 1.0F)),
          dt_bias(make_f32(std::size_t(H), 17, -2.0F, 0.0F)),
          state(make_f32(std::size_t(128) * 64 * H, 61, -0.1F, 0.1F)),
          out(make_zeros(std::size_t(64) * H * T * 2)), scratch(chunked_workspace(heads, tokens)) {}

    static std::size_t chunked_workspace(std::int32_t heads, std::int32_t tokens) {
        chunked::force_route_for_test(1);
        const std::size_t bytes = chunked::workspace_bytes(heads, tokens);
        chunked::force_route_for_test(0);
        return bytes + 256;
    }

    void call(cudaStream_t s, int sms) {
        WorkspaceArena arena(DeviceSpan{scratch.p, scratch.bytes});
        const Tensor si(state.p, DType::FP32, {128, 64, H});
        Tensor so(state.p, DType::FP32, {128, 64, H});
        Tensor to(out.p, DType::BF16, {64, H, T});
        ops::gated_delta_product(
            Tensor(q.p, DType::BF16, {128, H, T}), Tensor(k.p, DType::BF16, {128, 3, H, T}),
            Tensor(v.p, DType::BF16, {64, 3, H, T}), Tensor(a.p, DType::BF16, {H, T}),
            Tensor(b.p, DType::BF16, {3, H, T}), Tensor(a_log.p, DType::FP32, {H}),
            Tensor(dt_bias.p, DType::FP32, {H}), arena, si, so, to, {s, sms});
    }

    void prepare_only(cudaStream_t s) {
        chunked::Arguments args;
        args.q       = static_cast<const __nv_bfloat16*>(q.p);
        args.k       = static_cast<const __nv_bfloat16*>(k.p);
        args.v       = static_cast<const __nv_bfloat16*>(v.p);
        args.a       = static_cast<const __nv_bfloat16*>(a.p);
        args.b       = static_cast<const __nv_bfloat16*>(b.p);
        args.a_log   = static_cast<const float*>(a_log.p);
        args.dt_bias = static_cast<const float*>(dt_bias.p);
        args.packets = static_cast<chunked::Packet*>(scratch.p);
        args.heads   = H;
        args.tokens  = T;
        args.begin   = 0;
        args.end     = chunked::chunk_count(T);
        chunked::launch_prepare(args, false, s);
    }
};

double gdn(const Context& c, std::int32_t H, std::int32_t tokens) {
    DeviceBuffer q    = make_bf16(std::size_t(128 * H) * tokens, 71);
    DeviceBuffer k    = make_bf16(std::size_t(128 * H) * tokens, 72);
    DeviceBuffer v    = make_bf16(std::size_t(128 * H) * tokens, 73);
    DeviceBuffer g    = make_f32(std::size_t(H) * tokens, 74, -0.5F, 0.0F);
    DeviceBuffer beta = make_f32(std::size_t(H) * tokens, 75, 0.0F, 1.0F);
    DeviceBuffer st   = make_f32(std::size_t(128 * 128 * H), 76, -0.1F, 0.1F);
    DeviceBuffer o    = make_zeros(std::size_t(128 * H) * tokens * 2);
    DeviceBuffer sc(std::max<std::size_t>(
        ops::gated_delta_net_workspace_capacity_bytes(H, H, tokens, tokens), 256));
    WorkspaceArena wa(DeviceSpan{sc.p, sc.bytes});
    Tensor tst(st.p, DType::FP32, {128, 128, H});
    Tensor tout(o.p, DType::BF16, {128, H, tokens});
    return time_call(c, [&](cudaStream_t s) {
        ops::gated_delta_net(
            Tensor(q.p, DType::BF16, {128, H, tokens}), Tensor(k.p, DType::BF16, {128, H, tokens}),
            Tensor(v.p, DType::BF16, {128, H, tokens}), Tensor(g.p, DType::FP32, {H, tokens}),
            Tensor(beta.p, DType::FP32, {H, tokens}), 1.0F / std::sqrt(128.0F), true, wa, tst, tout,
            {s, c.sms});
    });
}

double gdp(const Context& c, Problem& p, int route, int tile, int pieces = 0) {
    chunked::force_route_for_test(route);
    chunked::force_value_tile_for_test(tile);
    chunked::force_pieces_for_test(pieces);
    const double us = time_call(c, [&](cudaStream_t s) { p.call(s, c.sms); });
    chunked::force_route_for_test(0);
    chunked::force_value_tile_for_test(0);
    chunked::force_pieces_for_test(0);
    return us;
}

} // namespace

int main(int argc, char** argv) {
    bool sweep = true;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--repeat" && i + 1 < argc) { g_repeat = std::atoi(argv[++i]); }
        if (arg == "--warmup" && i + 1 < argc) { g_warmup = std::atoi(argv[++i]); }
        if (arg == "--no-sweep") { sweep = false; }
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
    {
        Problem p(12, 4096);
        const double native = gdp(c, p, 0, 0);
        double split[4];
        for (int i = 0; i < 4; ++i) { split[i] = gdp(c, p, 1, 0, 1 << i); }
        const double wide   = gdp(c, p, 1, 4);
        const double packet = time_call(c, [&](cudaStream_t s) { p.prepare_only(s); });
        const double comp = gdn(c, 12, 3 * 4096), gdn12 = gdn(c, 12, 4096);
        std::printf("gdp prefill H=12 T=4096 chunked (rule)     %10.3f us\n", native);
        for (int i = 0; i < 4; ++i) {
            std::printf("gdp prefill H=12 T=4096 chunked %d piece(s) %10.3f us\n", 1 << i,
                        split[i]);
        }
        std::printf("gdp prefill H=12 T=4096 chunked stripe 32  %10.3f us\n", wide);
        std::printf("  packets alone                            %10.3f us\n", packet);
        std::printf("  composite gated_delta_net 12/12, 3T      %10.3f us\n", comp);
        std::printf("  gated_delta_net 12/12, T                 %10.3f us\n", gdn12);
        std::printf("  ratios: native/composite = %.3f, native/gdn12 = %.3f, budget %.1f us\n",
                    native / comp, native / gdn12, std::min(0.5 * comp, 1.5 * gdn12));
    }
    {
        Problem p(24, 4096);
        std::printf("gdp prefill H=24 T=4096 chunked (rule)     %10.3f us\n", gdp(c, p, 0, 0));
    }
    if (sweep) {
        for (const std::int32_t T : {1, 2, 3, 4, 5, 6, 8, 16, 64}) {
            Problem p(12, T);
            std::printf("gdp prefill H=12 T=%-4d recurrent %9.3f us  chunked %9.3f us\n", T,
                        gdp(c, p, 2, 0), gdp(c, p, 1, 0));
        }
    }
    CUDA_CHECK(cudaStreamDestroy(c.stream));
    return 0;
}
