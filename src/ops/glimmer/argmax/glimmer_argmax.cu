// ninfer::ops - glimmer_argmax_f32 and its two-rank form (ninfer/ops/glimmer_argmax.h): kBlocks
// blocks per column take the maximum of their slice of the vocabulary (lowest index among equal
// finite maxima), then one block per column takes it over the slices in order.
#include "ninfer/ops/glimmer_argmax.h"

#include "core/device.h"
#include "ops/common/validate.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kBlocks  = 64; // per column
constexpr int kThreads = 256;

struct Candidate {
    float value;
    std::int32_t index; // -1: none
};

// `b` replaces `a` when it is a candidate and a is none, or b is larger, or equal with a lower
// index (the order greedy_argmax_f32 keeps).
__device__ __forceinline__ Candidate better(Candidate a, Candidate b) {
    if (b.index >= 0 &&
        (a.index < 0 || b.value > a.value || (b.value == a.value && b.index < a.index))) {
        return b;
    }
    return a;
}

__device__ __forceinline__ Candidate warp_best(Candidate c) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const Candidate other{__shfl_xor_sync(0xFFFFFFFFU, c.value, offset),
                              __shfl_xor_sync(0xFFFFFFFFU, c.index, offset)};
        c = better(c, other);
    }
    return c;
}

__launch_bounds__(kThreads) __global__
    void block_maxima_kernel(const float* __restrict__ logits, std::int64_t physical_rows,
                             int domain, Candidate* __restrict__ partials) {
    const int slice     = (domain + kBlocks - 1) / kBlocks;
    const int begin     = static_cast<int>(blockIdx.x) * slice;
    const int end       = min(domain, begin + slice);
    const float* column = logits + static_cast<std::int64_t>(blockIdx.y) * physical_rows;
    Candidate best{-INFINITY, -1};
    for (int v = begin + static_cast<int>(threadIdx.x); v < end; v += kThreads) {
        const float value = column[v];
        if (isfinite(value)) { best = better(best, Candidate{value, v}); }
    }
    best = warp_best(best);
    __shared__ Candidate warps[kThreads / 32];
    if (threadIdx.x % 32 == 0) { warps[threadIdx.x / 32] = best; }
    __syncthreads();
    if (threadIdx.x < 32) {
        best = threadIdx.x < kThreads / 32 ? warps[threadIdx.x] : Candidate{-INFINITY, -1};
        best = warp_best(best);
        if (threadIdx.x == 0) { partials[blockIdx.y * kBlocks + blockIdx.x] = best; }
    }
}

// The best of a column's slices, on thread 0.
__device__ __forceinline__ Candidate column_best(const Candidate* __restrict__ partials) {
    static_assert(kBlocks == 64);
    __shared__ Candidate halves[2];
    Candidate best = partials[blockIdx.x * kBlocks + threadIdx.x];
    best           = warp_best(best);
    if (threadIdx.x % 32 == 0) { halves[threadIdx.x / 32] = best; }
    __syncthreads();
    return better(halves[0], halves[1]);
}

__launch_bounds__(kBlocks) __global__
    void column_argmax_kernel(const Candidate* __restrict__ partials,
                              std::int32_t* __restrict__ out) {
    const Candidate best = column_best(partials);
    if (threadIdx.x == 0 && best.index >= 0) { out[blockIdx.x] = best.index; }
}

// A column's pairs: rank 0's (value, row), then rank 1's.
__launch_bounds__(kBlocks) __global__
    void column_pair_kernel(const Candidate* __restrict__ partials, int rank, int first_row,
                            float4* __restrict__ pairs) {
    const Candidate best = column_best(partials);
    if (threadIdx.x != 0) { return; }
    const float value = best.index >= 0 ? best.value : 0.0F;
    const float row   = best.index >= 0 ? static_cast<float>(first_row + best.index) : -1.0F;
    pairs[blockIdx.x] =
        rank == 0 ? make_float4(value, row, 0.0F, 0.0F) : make_float4(0.0F, 0.0F, value, row);
}

// One thread per column.
__global__ void pair_argmax_kernel(const float4* __restrict__ pairs, int columns,
                                   std::int32_t* __restrict__ out) {
    const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= columns) { return; }
    const float4 pair    = pairs[c];
    const Candidate best = better(Candidate{pair.x, static_cast<std::int32_t>(pair.y)},
                                  Candidate{pair.z, static_cast<std::int32_t>(pair.w)});
    if (best.index >= 0) { out[c] = best.index; }
}

constexpr int kPairThreads          = 32;
constexpr std::int32_t kExactF32Row = 1 << 24;

[[noreturn]] void reject(const std::string& what) {
    throw std::invalid_argument("glimmer_argmax: " + what);
}

// The maxima of the columns' slices into `partials`.
Candidate* launch_block_maxima(const Tensor& logits, std::int32_t domain, Tensor& partials,
                               cudaStream_t stream) {
    const std::int32_t columns = logits.ne[1];
    if (logits.data == nullptr || logits.dtype != DType::FP32 || !logits.is_contiguous() ||
        logits.ne[2] != 1 || logits.ne[3] != 1 || columns < 1) {
        reject("logits must be contiguous FP32 [rows, C] with C >= 1");
    }
    if (domain < 1 || domain > logits.ne[0]) { reject("domain must be in [1, rows]"); }
    if (partials.data == nullptr || !partials.is_contiguous() ||
        partials.bytes() < glimmer_argmax_partial_bytes(columns) ||
        reinterpret_cast<std::uintptr_t>(partials.data) % alignof(Candidate) != 0) {
        reject("partials must hold glimmer_argmax_partial_bytes(C) aligned bytes");
    }
    if (detail::overlaps(partials, logits)) { reject("logits and partials must not overlap"); }
    auto* candidates = static_cast<Candidate*>(partials.data);
    block_maxima_kernel<<<dim3(kBlocks, static_cast<unsigned>(columns)), kThreads, 0, stream>>>(
        static_cast<const float*>(logits.data), logits.ne[0], domain, candidates);
    CUDA_CHECK(cudaGetLastError());
    return candidates;
}

void require_out(const Tensor& out, std::int32_t columns) {
    if (out.data == nullptr || out.dtype != DType::I32 || !out.is_contiguous() ||
        out.numel() != columns) {
        reject("out must be contiguous I32 [C]");
    }
}

void require_pairs(const Tensor& pairs) {
    if (pairs.data == nullptr || pairs.dtype != DType::FP32 || !pairs.is_contiguous() ||
        pairs.ne[0] != 2 || pairs.ne[1] != 2 || pairs.ne[2] < 1 || pairs.ne[3] != 1 ||
        reinterpret_cast<std::uintptr_t>(pairs.data) % alignof(float4) != 0) {
        reject("pairs must be contiguous, aligned FP32 [2, 2, C]");
    }
}

} // namespace

std::size_t glimmer_argmax_partial_bytes(std::int32_t columns) {
    return static_cast<std::size_t>(columns < 1 ? 0 : columns) * kBlocks * sizeof(Candidate);
}

void glimmer_argmax_f32(const Tensor& logits, std::int32_t domain, Tensor& partials, Tensor& out,
                        cudaStream_t stream) {
    require_out(out, logits.ne[1]);
    if (detail::overlaps(out, logits) || detail::overlaps(partials, out)) {
        reject("logits, partials and out must not overlap");
    }
    const Candidate* candidates = launch_block_maxima(logits, domain, partials, stream);
    column_argmax_kernel<<<static_cast<unsigned>(logits.ne[1]), kBlocks, 0, stream>>>(
        candidates, static_cast<std::int32_t*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void glimmer_argmax_pack(const Tensor& logits, std::int32_t domain, int rank,
                         std::int32_t first_row, Tensor& partials, Tensor& pairs,
                         cudaStream_t stream) {
    require_pairs(pairs);
    if (pairs.ne[2] != logits.ne[1]) { reject("pairs and logits must have the same columns"); }
    if (rank < 0 || rank > 1 || first_row < 0 || domain > kExactF32Row - first_row) {
        reject("rank must be 0 or 1 and the rows exact in FP32");
    }
    if (detail::overlaps(pairs, logits) || detail::overlaps(partials, pairs)) {
        reject("logits, partials and pairs must not overlap");
    }
    const Candidate* candidates = launch_block_maxima(logits, domain, partials, stream);
    column_pair_kernel<<<static_cast<unsigned>(logits.ne[1]), kBlocks, 0, stream>>>(
        candidates, rank, first_row, static_cast<float4*>(pairs.data));
    CUDA_CHECK(cudaGetLastError());
}

void glimmer_argmax_select(const Tensor& pairs, Tensor& out, cudaStream_t stream) {
    require_pairs(pairs);
    const std::int32_t columns = pairs.ne[2];
    require_out(out, columns);
    if (detail::overlaps(pairs, out)) { reject("pairs and out must not overlap"); }
    pair_argmax_kernel<<<static_cast<unsigned>((columns + kPairThreads - 1) / kPairThreads),
                         kPairThreads, 0, stream>>>(static_cast<const float4*>(pairs.data), columns,
                                                    static_cast<std::int32_t*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
