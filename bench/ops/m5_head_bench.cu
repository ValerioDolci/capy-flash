// The Mistral 5 output head with FP32 logits (ops::head_f32 over split BF16 planes) against the
// BF16 ops::linear head at one rank's vocabulary shard of tp 2 (131 072 x 3 072, 0.805 GB of BF16)
// and of tp 1 (262 144), T = 1, 4, 8, 32 columns. The weight is far beyond L2: every call reads it
// from DRAM. Median of 20 eager calls after 3 warm-up calls; limit = the planes' bytes / 684 GB/s
// + 0.4 us.
#include "ninfer_bench_common.h"
#include "core/arena.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/m5_head.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <vector>

using namespace ninfer;

namespace {

Weight bf16_weight(const void* data, std::int32_t rows, std::int32_t k) {
    Weight w{};
    w.qtype   = QType::BF16;
    w.layout  = QuantLayout::Contiguous;
    w.payload = w.qdata = data;
    w.payload_bytes     = static_cast<std::uint64_t>(rows) * k * 2;
    w.ndim              = 2;
    w.n = w.shape[0] = w.padded_shape[0] = rows;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    return w;
}

double median_us(cudaStream_t s, const std::function<void()>& call) {
    for (int i = 0; i < 3; ++i) { call(); }
    std::vector<float> times;
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (int i = 0; i < 20; ++i) {
        cudaEventRecord(a, s);
        call();
        cudaEventRecord(b, s);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        times.push_back(ms * 1000.0F);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

} // namespace

int main() {
    constexpr std::int32_t K = 3072;
    cudaStream_t s;
    cudaStreamCreate(&s);
    for (const std::int32_t rows : {131072, 262144}) {
        const std::size_t wbytes = std::size_t(rows) * K * 2;
        void* w                  = nullptr;
        if (cudaMalloc(&w, wbytes) != cudaSuccess) {
            std::printf("skip V=%d: no memory\n", rows);
            continue;
        }
        cudaMemset(w, 0x3c, wbytes);
        const Weight weight = bf16_weight(w, rows, K);
        void *records = nullptr, *planes = nullptr;
        cudaMalloc(&records, std::size_t(rows) * sizeof(ops::SplitBf16Row));
        const auto* measured = static_cast<const ops::SplitBf16Row*>(records);
        const std::int64_t listed =
            ops::split_bf16_measure(weight, static_cast<ops::SplitBf16Row*>(records));
        const std::size_t split_bytes = ops::split_bf16_bytes(rows, K, listed);
        if (cudaMalloc(&planes, split_bytes) != cudaSuccess) {
            std::printf("skip V=%d: no memory for the planes\n", rows);
            cudaFree(records);
            cudaFree(w);
            continue;
        }
        const ops::SplitBf16 split = ops::split_bf16_pack(weight, measured, planes);
        for (const std::int32_t T : {1, 4, 8, 32}) {
            void *x = nullptr, *of = nullptr, *ob = nullptr;
            cudaMalloc(&x, std::size_t(K) * T * 2);
            cudaMemset(x, 0x3c, std::size_t(K) * T * 2);
            cudaMalloc(&of, std::size_t(rows) * T * 4);
            cudaMalloc(&ob, std::size_t(rows) * T * 2);
            const Tensor tx(x, DType::BF16, {K, T});
            Tensor tf(of, DType::FP32, {rows, T});
            Tensor tb(ob, DType::BF16, {rows, T});
            const std::size_t scratch = ops::linear_workspace_capacity_bytes(
                QType::BF16, rows, K, ops::LinearPolicy::A16Only, T, T);
            WorkspaceArena arena(scratch + (std::size_t(1) << 20));
            const double f32   = median_us(s, [&] { ops::head_f32(split, tx, tf, s); });
            const double b16   = median_us(s, [&] {
                auto scope = arena.scope();
                ops::linear(tx, weight, tb, ops::LinearPolicy::A16Only, arena, s);
            });
            const double limit = double(split_bytes) / 684e3 + 0.4;
            std::printf("V=%6d T=%2d  head_f32 %9.1f us  linear BF16 %9.1f us  limit %9.1f us\n",
                        rows, T, f32, b16, limit);
            cudaFree(x);
            cudaFree(of);
            cudaFree(ob);
        }
        cudaFree(planes);
        cudaFree(records);
        cudaFree(w);
    }
    return 0;
}
