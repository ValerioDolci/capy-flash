// ninfer::ops - Mistral 5 output head with FP32 logits and its greedy selection (m5_head.h).
#include "ninfer/ops/m5_head.h"

#include "core/device.h"
#include "ops/common/split_bf16.cuh"
#include "ops/common/validate.h"
#include "ops/common/warp.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int K            = 3072;
constexpr int kHeadThreads = 256;

void require(bool condition, const char* op, const std::string& message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

bool is_dense(const Tensor& t, DType dtype) {
    return t.dtype == dtype && t.data != nullptr && t.is_contiguous() && t.numel() > 0;
}

// One warp per head row; the pass's NC columns of x staged in shared memory; a lane's chain and the
// butterfly sum across the warp as ops/common/split_bf16.cuh states them.
template <int NC>
__global__ void __launch_bounds__(kHeadThreads)
    head_f32_kernel(SplitBf16 weight, const uint4* __restrict__ x, float* __restrict__ out) {
    extern __shared__ uint4 xs[]; // [NC][K / 8]
    for (int i = threadIdx.x; i < NC * K / 8; i += blockDim.x) { xs[i] = x[i]; }
    __syncthreads();
    const int lane = threadIdx.x % kWarpSize, warps = blockDim.x / kWarpSize;
    for (int v = blockIdx.x * warps + threadIdx.x / kWarpSize; v < weight.n;
         v += gridDim.x * warps) {
        const float scale = weight.rows[v].scale;
        float acc[NC]     = {};
        split_bf16::accumulate_row<K, NC>(weight, v, lane, xs, acc);
#pragma unroll
        for (int c = 0; c < NC; ++c) { acc[c] = warp_sum(acc[c]) * scale; }
        if (lane < NC) {
            float value = acc[0];
#pragma unroll
            for (int c = 1; c < NC; ++c) {
                if (lane == c) { value = acc[c]; }
            }
            out[static_cast<std::size_t>(lane) * weight.n + v] = value;
        }
    }
}

void launch_head(const SplitBf16& weight, const uint4* x, float* out, int columns, int sms,
                 cudaStream_t stream) {
    const auto pass = [&]<int NC>(int first) {
        const std::size_t shared = static_cast<std::size_t>(NC) * K * 2;
        if (shared > 40U * 1024U) {
            CUDA_CHECK(cudaFuncSetAttribute(head_f32_kernel<NC>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(shared)));
        }
        const int blocks = std::min((weight.n + 7) / 8, sms * (NC > 4 ? 2 : 4));
        head_f32_kernel<NC><<<blocks, kHeadThreads, shared, stream>>>(
            weight, x + static_cast<std::size_t>(first) * (K / 8),
            out + static_cast<std::size_t>(first) * weight.n);
    };
    for (int first = 0; first < columns;) {
        const int left = columns - first;
        if (left >= 8) {
            pass.template operator()<8>(first);
            first += 8;
        } else if (left >= 4) {
            pass.template operator()<4>(first);
            first += 4;
        } else if (left == 3) {
            pass.template operator()<3>(first);
            first += 3;
        } else if (left == 2) {
            pass.template operator()<2>(first);
            first += 2;
        } else {
            pass.template operator()<1>(first);
            first += 1;
        }
    }
}

struct Candidate {
    float value;
    std::int32_t index; // -1: none
};

// The larger value; the lower index among equal ones.
__device__ __forceinline__ Candidate better(Candidate a, Candidate b) {
    return b.index >= 0 &&
                   (a.index < 0 || b.value > a.value || (b.value == a.value && b.index < a.index))
               ? b
               : a;
}

__device__ __forceinline__ Candidate warp_best(Candidate best) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        best = better(best, Candidate{__shfl_xor_sync(0xFFFFFFFFU, best.value, offset),
                                      __shfl_xor_sync(0xFFFFFFFFU, best.index, offset)});
    }
    return best;
}

// The greedy rows' selection with sample()'s adjustment and mask: a cluster of kArgmaxBlocks blocks
// per column, every thread taking runs of kArgmaxRun rows, the first block the best of the blocks.
constexpr int kArgmaxBlocks  = 8;
constexpr int kArgmaxThreads = 1024;
constexpr int kArgmaxRun     = 4;

__global__ void __cluster_dims__(kArgmaxBlocks, 1, 1) __launch_bounds__(kArgmaxThreads)
    greedy_argmax_f32_kernel(const float* __restrict__ logits, std::int64_t physical_rows,
                             const SamplingConfig* __restrict__ configs, int domain,
                             std::int32_t* __restrict__ out) {
    const int b                  = static_cast<int>(blockIdx.x) / kArgmaxBlocks;
    const SamplingConfig* config = configs != nullptr ? configs + b : nullptr;
    if (config != nullptr && config->temperature > 0.0F) { return; }
    const float* column        = logits + static_cast<std::int64_t>(b) * physical_rows;
    const std::int32_t* counts = config != nullptr ? config->token_counts : nullptr;
    const std::uint32_t* words = config != nullptr ? config->mask.words : nullptr;
    const float presence       = config != nullptr ? config->presence_penalty : 0.0F;
    const float frequency      = config != nullptr ? config->frequency_penalty : 0.0F;
    const cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
    const int block                                 = static_cast<int>(cluster.block_rank());
    const int tid                                   = static_cast<int>(threadIdx.x);
    Candidate best{-INFINITY, -1};
    for (int first = (block * kArgmaxThreads + tid) * kArgmaxRun; first < domain;
         first += kArgmaxBlocks * kArgmaxThreads * kArgmaxRun) {
        float value[kArgmaxRun];
#pragma unroll
        for (int i = 0; i < kArgmaxRun; ++i) {
            value[i] = first + i < domain ? column[first + i] : -INFINITY;
        }
#pragma unroll
        for (int i = 0; i < kArgmaxRun; ++i) {
            const int v = first + i;
            if (v >= domain) { break; }
            if (words != nullptr && ((words[v / 32] >> (v % 32)) & 1U) == 0U) { continue; }
            if (counts != nullptr) {
                const std::int32_t c = counts[v];
                value[i]             = value[i] - presence * static_cast<float>(c > 0) -
                           frequency * static_cast<float>(c);
            }
            if (isfinite(value[i])) { best = better(best, Candidate{value[i], v}); }
        }
    }
    __shared__ Candidate of_warp[kArgmaxThreads / 32];
    __shared__ Candidate of_block[kArgmaxBlocks]; // the first block's copy is the one written
    static_assert(kArgmaxThreads / 32 == 32);
    best = warp_best(best);
    if (tid % 32 == 0) { of_warp[tid / 32] = best; }
    __syncthreads();
    if (tid < 32) {
        best = warp_best(of_warp[tid]);
        if (tid == 0) { *cluster.map_shared_rank(&of_block[block], 0) = best; }
    }
    cluster.sync();
    if (block == 0 && tid == 0) {
        best = of_block[0];
#pragma unroll
        for (int i = 1; i < kArgmaxBlocks; ++i) { best = better(best, of_block[i]); }
        if (best.index >= 0) { out[b] = best.index; }
    }
}

__global__ void convert_f32_to_bf16_kernel(const float* __restrict__ x,
                                           __nv_bfloat16* __restrict__ out, std::int64_t n) {
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        out[i] = __float2bfloat16_rn(x[i]);
    }
}

__global__ void concat_rows_f32_kernel(const float* __restrict__ first,
                                       const float* __restrict__ second, float* __restrict__ out,
                                       std::int64_t rows0, std::int64_t rows1, std::int64_t n) {
    const std::int64_t rows = rows0 + rows1;
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t c = i / rows;
        const std::int64_t r = i - c * rows;
        out[i]               = r < rows0 ? first[c * rows0 + r] : second[c * rows1 + (r - rows0)];
    }
}

int elementwise_blocks(std::int64_t n) {
    return static_cast<int>(std::min<std::int64_t>((n + 255) / 256, 4096));
}

} // namespace

void head_f32(const SplitBf16& weight, const Tensor& x, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "head_f32";
    require(weight.high != nullptr && weight.low != nullptr && weight.rows != nullptr &&
                weight.exceptions != nullptr && weight.n > 0 && weight.k == K,
            op, "weight must be a split head [V, 3072]");
    require(is_dense(x, DType::BF16) && x.ne[0] == K && x.ne[2] == 1 && x.ne[3] == 1 &&
                detail::aligned_to(x.data, 16),
            op, "x must be contiguous 16-byte aligned BF16 [K,T]");
    require(is_dense(out, DType::FP32) && out.ne[0] == weight.n && out.ne[1] == x.ne[1] &&
                out.ne[2] == 1 && out.ne[3] == 1,
            op, "out must be contiguous FP32 [V,T]");
    require(!detail::overlaps(out, x), op, "out must not overlap x");
    int device = 0, sms = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    launch_head(weight, static_cast<const uint4*>(x.data), static_cast<float*>(out.data), x.ne[1],
                sms, stream);
    CUDA_CHECK(cudaGetLastError());
}

void greedy_argmax_f32(const Tensor& logits, const SamplingConfig* configs,
                       std::int32_t token_domain, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "greedy_argmax_f32";
    require(is_dense(logits, DType::FP32) && logits.ne[2] == 1 && logits.ne[3] == 1, op,
            "logits must be contiguous FP32 [rows,B]");
    require(token_domain >= 1 && token_domain <= logits.ne[0], op,
            "token_domain must be in [1, logits rows]");
    require(is_dense(out, DType::I32) && out.numel() == logits.ne[1], op,
            "out must be contiguous I32 [B]");
    greedy_argmax_f32_kernel<<<static_cast<unsigned>(logits.ne[1]) * kArgmaxBlocks, kArgmaxThreads,
                               0, stream>>>(static_cast<const float*>(logits.data), logits.ne[0],
                                            configs, token_domain,
                                            static_cast<std::int32_t*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void convert_f32_to_bf16(const Tensor& x, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "convert_f32_to_bf16";
    require(is_dense(x, DType::FP32), op, "x must be contiguous FP32");
    require(is_dense(out, DType::BF16) && out.numel() == x.numel(), op,
            "out must be contiguous BF16 with x's element count");
    require(!detail::overlaps(out, x), op, "out must not overlap x");
    const std::int64_t n = x.numel();
    convert_f32_to_bf16_kernel<<<elementwise_blocks(n), 256, 0, stream>>>(
        static_cast<const float*>(x.data), static_cast<__nv_bfloat16*>(out.data), n);
    CUDA_CHECK(cudaGetLastError());
}

void concat_rows_f32(const Tensor& first, const Tensor& second, Tensor& destination,
                     cudaStream_t stream) {
    constexpr const char* op = "concat_rows_f32";
    require(is_dense(first, DType::FP32) && is_dense(second, DType::FP32) &&
                is_dense(destination, DType::FP32),
            op, "operands must be contiguous FP32");
    const std::int64_t columns = destination.ne[1];
    require(first.ne[1] == columns && second.ne[1] == columns &&
                destination.ne[0] == first.ne[0] + second.ne[0] &&
                destination.numel() == destination.ne[0] * columns,
            op, "destination must be [rows0 + rows1, C] of [rows0, C] and [rows1, C]");
    require(!detail::overlaps(destination, first) && !detail::overlaps(destination, second), op,
            "destination must not overlap an input");
    const std::int64_t n = destination.numel();
    concat_rows_f32_kernel<<<elementwise_blocks(n), 256, 0, stream>>>(
        static_cast<const float*>(first.data), static_cast<const float*>(second.data),
        static_cast<float*>(destination.data), first.ne[0], second.ne[0], n);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
