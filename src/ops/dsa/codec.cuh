#pragma once

// FP8 E4M3FN group codec of the DSA planes (dsa.h): one power-of-two FP32 scale per group of 128,
// rounded up from amax / 448, and saturating round-to-nearest-even codes.

#include <cuda_fp8.h>

#include <cstdint>

namespace ninfer::ops::dsa {

inline constexpr int kGroup        = 128;
inline constexpr float kFp8Max     = 448.0F;
inline constexpr int kPageShift    = 6;
inline constexpr int kPageMask     = 63;
inline constexpr int kGroupsPerRow = 2; // attention K or V row of 256

struct GroupScale {
    float scale;   // power of two, or zero for an all-zero group
    float inverse; // 1 / scale, or zero
};

__device__ __forceinline__ GroupScale group_scale(float absmax) {
    const float raw   = __fdiv_rn(absmax, kFp8Max);
    const float scale = __uint_as_float((__float_as_uint(raw) + 0x007FFFFFU) & 0x7F800000U);
    return {scale, scale == 0.0F ? 0.0F : __frcp_rn(scale)};
}

// Four codes of x * inverse, packed little-endian (x0 in the low byte).
__device__ __forceinline__ std::uint32_t encode4(float x0, float x1, float x2, float x3,
                                                 float inverse) {
    const std::uint32_t lo = __nv_cvt_float2_to_fp8x2(
        make_float2(__fmul_rn(x0, inverse), __fmul_rn(x1, inverse)), __NV_SATFINITE, __NV_E4M3);
    const std::uint32_t hi = __nv_cvt_float2_to_fp8x2(
        make_float2(__fmul_rn(x2, inverse), __fmul_rn(x3, inverse)), __NV_SATFINITE, __NV_E4M3);
    return lo | (hi << 16);
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, offset));
    }
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFU, v, offset));
    }
    return v;
}

// Element offset of (leading, cache position) in a page-major [X, 64, 1, pages] plane.
template <int X>
__device__ __forceinline__ std::int64_t plane_offset(const std::int32_t* table,
                                                     std::int32_t position, int leading) {
    const std::int64_t page = table[position >> kPageShift];
    return (page * 64 + (position & kPageMask)) * X + leading;
}

} // namespace ninfer::ops::dsa
