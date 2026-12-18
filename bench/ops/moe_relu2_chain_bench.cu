// moe_slots_relu2 at decode: N calls of the Op in one CUDA Graph, each
// on its own slots (distinct expert weights, the L2 flushed before the graph), T columns with
// `hits` of their 10 routed experts resident (the others are the CPU's); the row is the graph
// time / N against B / 684 GB/s + 0.40 us, B = the bytes of the call's distinct resident experts
// (3 342 336 each). The single cold launch is reported too (it does not decide).
//
//   ninfer_moe_relu2_chain_bench [--chain 64] [--repeat 200] [--warmup 20]
#include "ninfer_bench_common.h"

#include "core/arena.h"
#include "core/device.h"
#include "ninfer/ops/moe_relu2.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::bench;

namespace {

int g_warmup = 20;
int g_repeat = 200;
int g_chain  = 64;

constexpr std::int32_t kExperts = 512;
constexpr std::int32_t kTopK    = 10;
constexpr auto& g               = ops::kMoeM5Nano;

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
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    L2FlushBuffer flush(std::size_t{256} << 20);

    // Slot-major pool: every call of the chain owns kTopK slots.
    const std::int64_t up_c = g.up_code_bytes(), up_s = g.up_scale_bytes();
    const std::int64_t dn_c = g.down_code_bytes(), dn_s = g.down_scale_bytes();
    const std::int64_t slot  = up_c + up_s + dn_c + dn_s;
    const std::int32_t slots = g_chain * kTopK;
    DeviceBuffer pool(static_cast<std::size_t>(slot) * slots);
    CUDA_CHECK(fixture::fill_bytes(pool.p, pool.bytes, 0x5150));
    auto* base = static_cast<std::byte*>(pool.p);
    for (std::int32_t s = 0; s < slots; ++s) {
        // Scale words of the model's range.
        CUDA_CHECK(cudaMemset(base + s * slot + up_c, 120, static_cast<std::size_t>(up_s)));
        CUDA_CHECK(
            cudaMemset(base + s * slot + up_c + up_s + dn_c, 120, static_cast<std::size_t>(dn_s)));
    }
    const ops::Relu2SlotPool view{
        .up_codes    = {base, slot},
        .up_scales   = {base + up_c, slot},
        .down_codes  = {base + up_c + up_s, slot},
        .down_scales = {base + up_c + up_s + dn_c, slot},
        .slots       = slots,
    };
    WorkspaceArena work(ops::moe_slots_relu2_workspace_bytes(g, ops::kMoeSlotsMaxTokens) +
                        (1 << 20));
    const std::int32_t max_t = ops::kMoeSlotsMaxTokens;
    DeviceBuffer x = make_bf16(static_cast<std::size_t>(g.hidden) * max_t, 7, -1.0F, 1.0F);
    DeviceBuffer out(static_cast<std::size_t>(g.hidden) * max_t * 4);
    // Every column routes experts 0..9 with weight 0.1; call i's table puts expert j < hits in its
    // slot i * kTopK + j and leaves the others not resident.
    std::vector<std::int32_t> ids_host(static_cast<std::size_t>(kTopK) * max_t);
    std::vector<float> w_host(ids_host.size(), 0.1F);
    for (std::size_t i = 0; i < ids_host.size(); ++i) {
        ids_host[i] = static_cast<std::int32_t>(i % kTopK);
    }
    DeviceBuffer ids(ids_host.size() * 4), weights(w_host.size() * 4);
    CUDA_CHECK(cudaMemcpy(ids.p, ids_host.data(), ids.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(weights.p, w_host.data(), weights.bytes, cudaMemcpyHostToDevice));
    DeviceBuffer tables(static_cast<std::size_t>(g_chain) * kExperts * 4);

    std::printf("device %s, moe_slots_relu2, cold L2 graph replay, warmup %d, repeat %d (median), "
                "chains of %d calls\n",
                props.name, g_warmup, g_repeat, g_chain);
    for (const std::int32_t T : {1, 4}) {
        for (const std::int32_t hits : {1, 2, 5, 10}) {
            std::vector<std::int32_t> t_host(static_cast<std::size_t>(g_chain) * kExperts, -1);
            for (std::int32_t i = 0; i < g_chain; ++i) {
                for (std::int32_t j = 0; j < hits; ++j) {
                    t_host[static_cast<std::size_t>(i) * kExperts + j] = i * kTopK + j;
                }
            }
            CUDA_CHECK(cudaMemcpy(tables.p, t_host.data(), tables.bytes, cudaMemcpyHostToDevice));
            const Tensor tx(x.p, DType::BF16, {g.hidden, T});
            const Tensor tid(ids.p, DType::I32, {kTopK, T});
            const Tensor tw(weights.p, DType::FP32, {kTopK, T});
            Tensor to(out.p, DType::FP32, {g.hidden, T});
            const auto call = [&](cudaStream_t s, int i) {
                auto scope = work.scope();
                const ops::Relu2SlotsLayer layer{g,
                                                 Tensor(static_cast<std::int32_t*>(tables.p) +
                                                            static_cast<std::size_t>(i) * kExperts,
                                                        DType::I32, {kExperts})};
                ops::moe_slots_relu2(tx, tid, tw, layer, view, ops::MoeSlotsOutput::Store, to, work,
                                     s);
            };
            TimedGraph single;
            single.capture(stream, [&](cudaStream_t s) { call(s, 0); });
            const double one =
                measure_cold_graph(single, flush, stream, g_warmup, g_repeat).median_us;
            TimedGraph chain;
            chain.capture(stream, [&](cudaStream_t s) {
                for (int i = 0; i < g_chain; ++i) { call(s, i); }
            });
            const double us =
                measure_cold_graph(chain, flush, stream, g_warmup, g_repeat).median_us / g_chain;
            const double bytes = static_cast<double>(slot) * hits;
            const double limit = bytes / 684.0e3 + 0.40;
            std::printf("chain moe_slots_relu2 T=%d hits %2d %9.3f us  B=%10.0f  limit "
                        "B/684+0.40=%8.3f us  %s  (%.0f GB/s; single cold %.3f us)\n",
                        T, hits, us, bytes, limit, us <= limit ? "PASS" : "FAIL",
                        bytes / (us * 1e3), one);
        }
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
