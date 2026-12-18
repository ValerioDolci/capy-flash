#pragma once

// Device helpers shared by the two kernels of the gated_delta_product chunked route.

#include "ops/gated_delta_product/chunked/launch.h"

#include "ops/common/math.cuh"

#include <cstdint>

namespace ninfer::ops::detail::gated_delta_product::chunked {

inline constexpr int kRowElements  = 128; // BF16 key elements of one K or Q row
inline constexpr int kUnitsPerRow  = kRowElements / 8;
inline constexpr float kQueryScale = 0.088388347648318440550F; // 128^-1/2

// Element (row, col) of a [rows][128] BF16 tile whose 16-byte units are XOR-swizzled by the row,
// so that ldmatrix over eight consecutive rows touches eight distinct bank groups.
__device__ __forceinline__ int row_index(int row, int col) {
    return row * kRowElements + (col ^ ((row & 7) << 3));
}

__device__ __forceinline__ float round_tf32(float x) {
    std::uint32_t bits;
    asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(bits) : "f"(x));
    return __uint_as_float(bits);
}

__device__ __forceinline__ unsigned tf32_bits(float x) { return __float_as_uint(round_tf32(x)); }

// x0, x1 as BF16 pairs hi + lo with hi + lo = x to about 2^-17 relative (x0 in the low halves).
__device__ __forceinline__ void split_bf16x2(float x0, float x1, unsigned& hi, unsigned& lo) {
    hi = pack_bf16x2(x0, x1);
    lo = pack_bf16x2(x0 - __uint_as_float(hi << 16), x1 - __uint_as_float(hi & 0xffff0000U));
}

// The 8 x 8 BF16 matrix whose row (lane / 4) columns 2 (lane % 4) + {0, 1} the lane holds,
// transposed in the same fragment layout.
__device__ __forceinline__ unsigned transpose_8x8(unsigned x) {
    unsigned y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
    return y;
}

// Packets of chunks [args.begin, args.end); `dependent`: launched as a programmatic dependent of
// the previous piece's recurrence (launch.h).
void launch_prepare(const Arguments& args, bool dependent, cudaStream_t stream);

} // namespace ninfer::ops::detail::gated_delta_product::chunked
