#pragma once

// Kernel-side reads of a split BF16 matrix (ninfer/ops/split_bf16.h).
//
// A warp reads a row in steps of 512 weights: lane l takes weights 512 q + 8 l + j and
// 512 q + 256 + 8 l + j (j < 8), 16 consecutive bytes of the high plane and 8 of the low one. A
// chain of FMAs over them in that order is the chain of a warp that takes 8 consecutive BF16
// weights every 256. A K that is an odd multiple of 256 ends with a half step: 8 weights a lane,
// from 8 and 4 bytes.
//
// The `position` of a weight is the index of its byte in its row of the high plane. Word p / 8 of
// the row's low plane holds the half bytes of 8 consecutive positions.

#include "ninfer/ops/split_bf16.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::split_bf16 {

inline constexpr int kStep = 512;
// Exceptions of one row that share a code byte pair: the r-th carries 1 + r % kListStride.
inline constexpr unsigned kListStride = 255;

// The matrix's word for the kernels that deal its rows: 0 between two calls. Two calls over one
// matrix must not overlap on the device.
__device__ __forceinline__ std::uint32_t* row_counter(const SplitBf16& matrix) {
    return const_cast<std::uint32_t*>(matrix.exceptions) - 1;
}

// The weight index of position p in a row of k.
__host__ __device__ __forceinline__ int weight_index(int p, int k) {
    const int step = p - p % kStep;
    if (step + kStep > k) { return p; }
    return step + p % kStep / 16 * 8 + p % 16 / 8 * 256 + p % 8;
}

// Shift of position p's half byte in word p / 8 of the low plane.
__host__ __device__ __forceinline__ int low_shift(int p) {
    return 16 * (p % 8 / 4) + 8 * (p % 2) + (p % 4 < 2 ? 4 : 0);
}

// A lane's bytes of a step (N = 16) or of the half step (N = 8).
template <int N>
struct LaneBytes {
    static_assert(N == 16 || N == 8);
    unsigned high[N / 4];
    unsigned low[N / 8];
};

// Streaming loads: the bytes do not stay in L1.
__device__ __forceinline__ void load_lane(const std::uint8_t* high, const std::uint8_t* low,
                                          LaneBytes<16>& out) {
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(out.high[0]), "=r"(out.high[1]), "=r"(out.high[2]), "=r"(out.high[3])
                 : "l"(high));
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
                 : "=r"(out.low[0]), "=r"(out.low[1])
                 : "l"(low));
}

__device__ __forceinline__ void load_lane(const std::uint8_t* high, const std::uint8_t* low,
                                          LaneBytes<8>& out) {
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
                 : "=r"(out.high[0]), "=r"(out.high[1])
                 : "l"(high));
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(out.low[0]) : "l"(low));
}

// The weights divided by their row's scale, exact in FP32: +-[1, 2) * 2^-14 .. 2^0. Those of code 0
// come out wrong; has_escapes tells whether there are any, for_escapes visits them.
template <int N>
__device__ __forceinline__ void decode(const LaneBytes<N>& bytes, float (&weights)[N]) {
#pragma unroll
    for (int j = 0; j < N; ++j) {
        // Sign, code and upper mantissa from the high byte, the lower mantissa in the upper half
        // of the byte below; the shift leaves them at the sign, bits 26..20 and 19..16.
        const unsigned low  = bytes.low[j / 8];
        const unsigned half = j % 4 < 2 ? low : low << 4;
        const unsigned word = __byte_perm(half, bytes.high[j / 4],
                                          ((4U + j % 4) << 12) | ((2U * (j / 4 % 2) + j % 2) << 8));
        weights[j]          = __uint_as_float(
            (static_cast<unsigned>(static_cast<int>(word) >> 4) & 0x87FF0000U) | 0x38000000U);
    }
}

template <int N>
__device__ __forceinline__ bool has_escapes(const LaneBytes<N>& bytes) {
    // A byte's code plus 15 in place carries into its top bit unless the code is 0.
    constexpr unsigned kCode = 0x78787878U;
    unsigned carries         = 0x80808080U;
#pragma unroll
    for (int i = 0; i < N / 4; ++i) { carries &= (bytes.high[i] & kCode) + kCode; }
    return carries != 0x80808080U;
}

// Calls visit(j, word) with the BF16 word of every weight j < N of code 0. `list` is the row's
// part of the exceptions, `position` that of the lane's first weight.
template <int N, class Visit>
__device__ __forceinline__ void for_escapes(const LaneBytes<N>& bytes, const std::uint32_t* list,
                                            int position, Visit&& visit) {
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const unsigned high = (bytes.high[j / 4] >> (8 * (j % 4))) & 0xFFU;
        if ((high & 0x78U) != 0U) { continue; }
        const unsigned rest =
            (((high >> 4) & 8U) | (high & 7U)) << 4 | ((bytes.low[j / 8] >> low_shift(j)) & 15U);
        unsigned word = 0U;
        if (rest != 0U) {
            const std::uint32_t* entry = list + (rest - 1U);
            while ((*entry >> 16) != static_cast<unsigned>(position + j)) { entry += kListStride; }
            word = *entry & 0xFFFFU;
        }
        visit(j, word);
    }
}

// The first plane bytes of lane `lane` in row `row`.
struct LanePointers {
    const std::uint8_t* high;
    const std::uint8_t* low;
};

__device__ __forceinline__ LanePointers lane_pointers(const SplitBf16& m, int row, int lane) {
    const std::ptrdiff_t at = static_cast<std::ptrdiff_t>(row) * m.k;
    return {m.high + at + 16 * lane, m.low + at / 2 + 8 * lane};
}

// One lane of a warp per row: acc[c] += sum of weight / scale * x over the lane's weights of `row`,
// one FMA a weight in increasing step. x points at NC contiguous BF16 columns of K, in global or
// shared memory. The warp's sum of acc times the row's scale is the logit; the row's loads are all
// issued before the first is used, which keeps few warps at DRAM bandwidth.
//
// Scaling by a power of two commutes with every rounding: the result has the bits of the same
// chain over the BF16 words unless a partial sum or a listed weight / scale is subnormal or
// overflows in one of the two.
template <int K, int NC>
__device__ __forceinline__ void accumulate_row(const SplitBf16& m, int row, int lane,
                                               const uint4* x, float (&acc)[NC]) {
    static_assert(K % 256 == 0 && K >= kStep);
    constexpr int kSteps   = K / kStep;
    constexpr bool kHalf   = K % kStep != 0;
    constexpr int kVectors = K / 8; // uint4 of one column of x
    const LanePointers at  = lane_pointers(m, row, lane);
    LaneBytes<16> steps[kSteps];
    LaneBytes<8> half;
#pragma unroll
    for (int q = 0; q < kSteps; ++q) {
        load_lane(at.high + kStep * q, at.low + kStep / 2 * q, steps[q]);
    }
    if constexpr (kHalf) {
        load_lane(at.high + kStep * kSteps - 8 * lane, at.low + kStep / 2 * kSteps - 4 * lane,
                  half);
    }
    const auto chain = [&](const auto& bytes, auto& weights, int position, int vector) {
        constexpr int kWeights = sizeof(weights) / sizeof(float);
        decode(bytes, weights);
        if (has_escapes(bytes)) {
            const SplitBf16Row record = m.rows[row];
            // 2^(127 - E) by its exponent field.
            const float inverse = __uint_as_float(0x7F000000U - __float_as_uint(record.scale));
            for_escapes(
                bytes, m.exceptions + record.exceptions, position,
                [&](int j, unsigned word) { weights[j] = __uint_as_float(word << 16) * inverse; });
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int f = 0; f < kWeights / 8; ++f) {
                const uint4 packed      = x[c * kVectors + vector + 32 * f];
                const unsigned pairs[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const unsigned bits =
                        j % 2 == 0 ? pairs[j / 2] << 16 : pairs[j / 2] & 0xFFFF0000U;
                    acc[c] = fmaf(weights[8 * f + j], __uint_as_float(bits), acc[c]);
                }
            }
        }
    };
#pragma unroll
    for (int q = 0; q < kSteps; ++q) {
        float weights[16];
        chain(steps[q], weights, kStep * q + 16 * lane, 64 * q + lane);
    }
    if constexpr (kHalf) {
        float weights[8];
        chain(half, weights, kStep * kSteps + 8 * lane, 64 * kSteps + lane);
    }
}

} // namespace ninfer::ops::split_bf16
