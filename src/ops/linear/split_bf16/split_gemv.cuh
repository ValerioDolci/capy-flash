#pragma once

// GEMVs over the split planes of a BF16 matrix (split_linear.h), one output row a warp at a time.

#include "core/pdl.cuh"
#include "ops/common/pdl_launch.cuh"
#include "ops/common/split_bf16.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

namespace ninfer::ops::detail {

inline constexpr int kSplitGemvWarps   = 4;
inline constexpr int kSplitGemvThreads = kSplitGemvWarps * kWarpSize;

// One lane's weights of one row: 8 of every 256, 512 at a time (ops/common/split_bf16.cuh).
template <int K>
struct SplitLane {
    static_assert(K % 256 == 0);
    static constexpr int kSpans = K / 256;
    static constexpr int kSteps = K / split_bf16::kStep;
    static constexpr bool kHalf = K % split_bf16::kStep != 0;

    split_bf16::LaneBytes<16> steps[kSteps];
    split_bf16::LaneBytes<8> half;

    // Issues every load of the row.
    __device__ __forceinline__ void load(const SplitBf16& matrix, int row, int lane) {
        const split_bf16::LanePointers at = split_bf16::lane_pointers(matrix, row, lane);
#pragma unroll
        for (int q = 0; q < kSteps; ++q) {
            split_bf16::load_lane(at.high + split_bf16::kStep * q,
                                  at.low + split_bf16::kStep / 2 * q, steps[q]);
        }
        if constexpr (kHalf) {
            split_bf16::load_lane(at.high + split_bf16::kStep * kSteps - 8 * lane,
                                  at.low + split_bf16::kStep / 2 * kSteps - 4 * lane, half);
        }
    }

    // Position of the first weight of step q, or of the half step q = kSteps, in the row's high
    // plane.
    __device__ __forceinline__ static int position(int q, int lane) {
        return split_bf16::kStep * q + (q < kSteps ? 16 : 8) * lane;
    }
};

// The weights of N consecutive bytes from `position` of a row, divided by the row's scale.
template <int N>
__device__ __forceinline__ void
split_gemv_weights(const split_bf16::LaneBytes<N>& bytes, const SplitBf16Row& record,
                   const std::uint32_t* exceptions, int position, float (&weights)[N]) {
    split_bf16::decode(bytes, weights);
    if (split_bf16::has_escapes(bytes)) {
        // 2^(127 - E) by its exponent field.
        const float inverse = __uint_as_float(0x7F000000U - __float_as_uint(record.scale));
        split_bf16::for_escapes(
            bytes, exceptions + record.exceptions, position,
            [&](int j, unsigned word) { weights[j] = __uint_as_float(word << 16) * inverse; });
    }
}

// acc[c] += the products of 8 weights with the vector values[c * (K / 8)], in increasing K.
template <int K, int NC>
__device__ __forceinline__ void
split_gemv_chain(const float* weights, const uint4* __restrict__ values, float (&acc)[NC]) {
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const uint4 packed      = values[c * (K / 8)];
        const unsigned pairs[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned bits = j % 2 == 0 ? pairs[j / 2] << 16 : pairs[j / 2] & 0xFFFF0000U;
            acc[c]              = fmaf(weights[j], __uint_as_float(bits), acc[c]);
        }
    }
}

// One row times NC columns of x, rounded once to BF16, by one warp. `bytes` and `record` are the
// row's.
//
// The arithmetic of bf16_generic_gemv_kernel<Sums> (bf16/bf16_generic.cu): lane l chains its FMAs
// over 8 consecutive weights of the 256-weight spans s, s + Sums, ... in increasing K, the lanes'
// chains add up in the butterfly of warp_sum, and the Sums values add up in order from 0. Here the
// spans go in pairs, the 16 bytes of a load: with 8 sums, 2p and 2p + 1 advance together. The chain
// runs on the weights divided by their row's scale, a power of two: the same bits as over the words
// unless a partial sum is subnormal or overflows in one of the two.
template <int K, int Sums, int NC>
__device__ __forceinline__ void
split_gemv_row(const SplitBf16& weight, int row, const SplitLane<K>& bytes,
               const SplitBf16Row& record, int lane, const uint4* __restrict__ x,
               __nv_bfloat16* __restrict__ out) {
    using Lane = SplitLane<K>;
    static_assert(Sums == 1 || Sums == 8);
    constexpr int kPairs  = (Lane::kSpans + 1) / 2;
    constexpr int kStride = Sums == 1 ? 1 : Sums / 2;
    float total[NC]       = {};
#pragma unroll
    for (int p = 0; p < (kStride < kPairs ? kStride : kPairs); ++p) {
        float first[NC] = {}, second[NC] = {};
#pragma unroll
        for (int q = p; q < kPairs; q += kStride) {
            const uint4* values = x + 2 * kWarpSize * q + lane;
            if (q < Lane::kSteps) {
                float weights[16];
                split_gemv_weights(bytes.steps[q], record, weight.exceptions,
                                   Lane::position(q, lane), weights);
                split_gemv_chain<K>(weights, values, first);
                split_gemv_chain<K>(weights + 8, values + kWarpSize, Sums == 1 ? first : second);
            } else {
                float weights[8];
                split_gemv_weights(bytes.half, record, weight.exceptions, Lane::position(q, lane),
                                   weights);
                split_gemv_chain<K>(weights, values, first);
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float sum = warp_sum(first[c]);
            total[c]        = Sums == 1 ? sum : total[c] + sum;
            if (Sums != 1 && 2 * p + 1 < Lane::kSpans) { total[c] += warp_sum(second[c]); }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            out[static_cast<std::size_t>(c) * weight.n + row] =
                __float2bfloat16(total[c] * record.scale);
        }
    }
}

// One row a warp: a short matrix, all of whose loads are in flight at once. They are issued before
// the wait for the previous kernel of the stream. With Beside that kernel did not write x
// (ops::linear_beside): the row is computed beside it and the wait comes last, so that this kernel
// still ends after it and the wait of the next one covers both.
template <int K, int Sums, int NC, bool Beside>
__global__ void __launch_bounds__(kSplitGemvThreads)
    split_gemv_kernel(SplitBf16 weight, const uint4* __restrict__ x,
                      __nv_bfloat16* __restrict__ out) {
    const int lane = threadIdx.x % kWarpSize;
    const int row  = blockIdx.x * kSplitGemvWarps + threadIdx.x / kWarpSize;
    SplitLane<K> bytes;
    bytes.load(weight, row, lane);
    const SplitBf16Row record = weight.rows[row];
    if constexpr (Beside) {
        pdl::trigger_dependents();
    } else {
        pdl_enter();
    }
    split_gemv_row<K, Sums, NC>(weight, row, bytes, record, lane, x, out);
    if constexpr (Beside) { pdl::wait_for_dependencies(); }
}

// A tall matrix: every warp starts from a row of its own and takes the others from the matrix's
// counter, one at a time, so that a block on an SM shared with a heavy kernel leaves its rows to
// the others instead of holding the call back. A row's number and its loads travel during the
// arithmetic of the row before it. Two blocks an SM keep DRAM busy. With at most 128 registers a
// thread each takes a quarter of the SM's and no shared memory: the kernels of the other stream run
// beside it from the first cycle, instead of behind a grid of one row a warp. The next kernel of
// this stream may launch once every row is dealt.
template <int K, int NC>
__global__ void __launch_bounds__(kSplitGemvThreads, 4)
    split_gemv_loop_kernel(SplitBf16 weight, const uint4* __restrict__ x,
                           __nv_bfloat16* __restrict__ out) {
    const int lane             = threadIdx.x % kWarpSize;
    const int warps            = gridDim.x * kSplitGemvWarps;
    std::uint32_t* const dealt = split_bf16::row_counter(weight);
    int row                    = blockIdx.x * kSplitGemvWarps + threadIdx.x / kWarpSize;
    int next                   = row + warps;
    SplitLane<K> ahead;
    ahead.load(weight, row, lane);
    SplitBf16Row ahead_record = weight.rows[row];
    pdl::wait_for_dependencies();
    while (true) {
        const SplitLane<K> bytes  = ahead;
        const SplitBf16Row record = ahead_record;
        const bool more           = next < weight.n;
        unsigned number           = 0;
        if (more) {
            ahead.load(weight, next, lane);
            ahead_record = weight.rows[next];
            // One number for each of the n - warps rows after the first ones: the last one takes
            // the counter back to 0.
            if (lane == 0) {
                number = atomicInc(dealt, static_cast<unsigned>(weight.n - warps - 1));
            }
        } else {
            pdl::trigger_dependents();
        }
        split_gemv_row<K, 1, NC>(weight, row, bytes, record, lane, x, out);
        if (!more) { break; }
        row  = next;
        next = 2 * warps + static_cast<int>(__shfl_sync(0xFFFFFFFFU, number, 0));
    }
}

} // namespace ninfer::ops::detail
