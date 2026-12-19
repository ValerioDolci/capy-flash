// ninfer::ops - glimmer_argmax_f32 (ninfer/ops/glimmer_argmax.h): kBlocks blocks per column take
// the maximum of their slice of the vocabulary (lowest index among equal finite maxima), then one
// block per column takes it over the slices in order.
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

__launch_bounds__(kBlocks) __global__
    void column_argmax_kernel(const Candidate* __restrict__ partials,
                              std::int32_t* __restrict__ out) {
    static_assert(kBlocks == 64);
    __shared__ Candidate halves[2];
    Candidate best = partials[blockIdx.x * kBlocks + threadIdx.x];
    best           = warp_best(best);
    if (threadIdx.x % 32 == 0) { halves[threadIdx.x / 32] = best; }
    __syncthreads();
    if (threadIdx.x == 0) {
        best = better(halves[0], halves[1]);
        if (best.index >= 0) { out[blockIdx.x] = best.index; }
    }
}

[[noreturn]] void reject(const std::string& what) {
    throw std::invalid_argument("glimmer_argmax_f32: " + what);
}

} // namespace

std::size_t glimmer_argmax_partial_bytes(std::int32_t columns) {
    return static_cast<std::size_t>(columns < 1 ? 0 : columns) * kBlocks * sizeof(Candidate);
}

void glimmer_argmax_f32(const Tensor& logits, std::int32_t domain, Tensor& partials, Tensor& out,
                        cudaStream_t stream) {
    const std::int32_t columns = logits.ne[1];
    if (logits.data == nullptr || logits.dtype != DType::FP32 || !logits.is_contiguous() ||
        logits.ne[2] != 1 || logits.ne[3] != 1 || columns < 1) {
        reject("logits must be contiguous FP32 [rows, C] with C >= 1");
    }
    if (domain < 1 || domain > logits.ne[0]) { reject("domain must be in [1, rows]"); }
    if (out.data == nullptr || out.dtype != DType::I32 || !out.is_contiguous() ||
        out.numel() != columns) {
        reject("out must be contiguous I32 [C]");
    }
    if (partials.data == nullptr || !partials.is_contiguous() ||
        partials.bytes() < glimmer_argmax_partial_bytes(columns) ||
        reinterpret_cast<std::uintptr_t>(partials.data) % alignof(Candidate) != 0) {
        reject("partials must hold glimmer_argmax_partial_bytes(C) aligned bytes");
    }
    if (detail::overlaps(out, logits) || detail::overlaps(partials, logits) ||
        detail::overlaps(partials, out)) {
        reject("logits, partials and out must not overlap");
    }
    auto* candidates = static_cast<Candidate*>(partials.data);
    block_maxima_kernel<<<dim3(kBlocks, static_cast<unsigned>(columns)), kThreads, 0, stream>>>(
        static_cast<const float*>(logits.data), logits.ne[0], domain, candidates);
    CUDA_CHECK(cudaGetLastError());
    column_argmax_kernel<<<static_cast<unsigned>(columns), kBlocks, 0, stream>>>(
        candidates, static_cast<std::int32_t*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
