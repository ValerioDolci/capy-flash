// ninfer::ops - top_candidates_f32 (ninfer/ops/top_candidates.h), one block per column:
//
//   1. the rows fall into kGroups groups (row v in group v % kGroups) and every thread keeps the
//      largest key of its kGroups / kThreads groups, reading the column once in order
//   2. a bisection over the keys' bits finds a threshold that `count` to 2 `count` groups' maxima
//      reach: distinct groups have distinct rows, so at least `count` rows of the column reach it
//   3. only the groups whose maximum reaches the threshold can hold a row that does: the threads
//      read those again, and write their rows at or above it
//
// A key is the value's order-preserving bits, 0 for a value that is not finite (below -FLT_MAX's).
#include "ninfer/ops/top_candidates.h"

#include "core/device.h"
#include "ops/common/validate.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kThreads   = 512;
constexpr int kOwn       = 8; // groups per thread
constexpr int kGroups    = kThreads * kOwn;
constexpr int kMaxCount  = 256;
constexpr unsigned kNone = 0U;

// -0 and +0 are equal values: both take +0's key.
__device__ __forceinline__ unsigned key_of(float value) {
    if (!isfinite(value)) { return kNone; }
    const unsigned bits = __float_as_uint(value + 0.0F);
    return (bits & 0x80000000U) != 0U ? ~bits : bits | 0x80000000U;
}

// The block's sum of the threads' values; every thread gets it.
__device__ __forceinline__ int block_sum(int value, int* warps) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xFFFFFFFFU, value, offset);
    }
    if (threadIdx.x % 32 == 0) { warps[threadIdx.x / 32] = value; }
    __syncthreads();
    int sum = 0;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) { sum += warps[w]; }
    __syncthreads();
    return sum;
}

__launch_bounds__(kThreads) __global__
    void top_candidates_kernel(const float* __restrict__ logits, std::int64_t physical_rows,
                               int domain, int count, int capacity, std::int32_t* counts,
                               TopCandidate* candidates) {
    const float* column = logits + static_cast<std::int64_t>(blockIdx.x) * physical_rows;
    const int thread    = static_cast<int>(threadIdx.x);
    unsigned best[kOwn] = {};
    for (int first = 0; first < domain; first += kGroups) {
#pragma unroll
        for (int own = 0; own < kOwn; ++own) {
            const int v = first + own * kThreads + thread;
            if (v < domain) { best[own] = max(best[own], key_of(column[v])); }
        }
    }

    __shared__ int warps[kThreads / 32];
    // At least min(count, groups with a finite value) maxima reach `low`; fewer than `count` reach
    // any key from `high` on.
    unsigned low = 1U, high = 0xFFFFFFFFU;
    while (high - low > 1U) {
        const unsigned middle = low + (high - low) / 2U;
        int reach             = 0;
#pragma unroll
        for (int own = 0; own < kOwn; ++own) { reach += best[own] >= middle ? 1 : 0; }
        reach = block_sum(reach, warps);
        if (reach < count) {
            high = middle;
        } else {
            low = middle;
            if (reach <= 2 * count) { break; }
        }
    }

    // The groups to read again, then their rows over all the threads.
    __shared__ int groups[kGroups];
    __shared__ int listed, written;
    if (thread == 0) { listed = written = 0; }
    __syncthreads();
#pragma unroll
    for (int own = 0; own < kOwn; ++own) {
        if (best[own] >= low) { groups[atomicAdd(&listed, 1)] = own * kThreads + thread; }
    }
    __syncthreads();
    const int per_group = (domain + kGroups - 1) / kGroups;
    const int items     = listed * per_group;
    TopCandidate* out   = candidates + static_cast<std::int64_t>(blockIdx.x) * capacity;
    for (int item = thread; item < items; item += kThreads) {
        const int v = groups[item / per_group] + (item % per_group) * kGroups;
        if (v >= domain) { continue; }
        const float value = column[v];
        if (key_of(value) >= low) {
            const int place = atomicAdd(&written, 1);
            if (place < capacity) { out[place] = TopCandidate{v, value}; }
        }
    }
    __syncthreads();
    if (thread == 0) { counts[blockIdx.x] = written <= capacity ? written : -1; }
}

[[noreturn]] void reject(const std::string& what) {
    throw std::invalid_argument("top_candidates_f32: " + what);
}

} // namespace

void top_candidates_f32(const Tensor& logits, std::int32_t domain, std::int32_t count,
                        std::int32_t capacity, Tensor& counts, Tensor& candidates,
                        cudaStream_t stream) {
    const std::int32_t columns = logits.ne[1];
    if (logits.data == nullptr || logits.dtype != DType::FP32 || !logits.is_contiguous() ||
        logits.ne[2] != 1 || logits.ne[3] != 1 || columns < 1) {
        reject("logits must be contiguous FP32 [rows, C] with C >= 1");
    }
    if (domain < 1 || domain > logits.ne[0] || domain > kTopCandidatesMaxDomain) {
        reject("domain must be in [1, min(rows, kTopCandidatesMaxDomain)]");
    }
    if (count < 1 || count > kMaxCount || capacity < 1) {
        reject("count must be in [1, 256] and capacity positive");
    }
    if (counts.data == nullptr || counts.dtype != DType::I32 || !counts.is_contiguous() ||
        counts.numel() != columns) {
        reject("counts must be contiguous I32 [C]");
    }
    if (candidates.data == nullptr || !candidates.is_contiguous() ||
        candidates.bytes() < sizeof(TopCandidate) * std::size_t(capacity) * std::size_t(columns) ||
        reinterpret_cast<std::uintptr_t>(candidates.data) % alignof(TopCandidate) != 0) {
        reject("candidates must hold TopCandidate [capacity, C], aligned");
    }
    if (detail::overlaps(counts, logits) || detail::overlaps(candidates, logits) ||
        detail::overlaps(candidates, counts)) {
        reject("logits, counts and candidates must not overlap");
    }
    top_candidates_kernel<<<static_cast<unsigned>(columns), kThreads, 0, stream>>>(
        static_cast<const float*>(logits.data), logits.ne[0], domain, count, capacity,
        static_cast<std::int32_t*>(counts.data), static_cast<TopCandidate*>(candidates.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
