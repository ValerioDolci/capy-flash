#pragma once

// Implements: include/ninfer/ops/rope.h (rope_axial_2d)
// Match: BF16 Q/K [64,16,T], 4-byte-aligned data and token stride. One CTA owns one token; lane j
// owns feature pair j of every head, so a warp reads and writes one contiguous 128-byte head.

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kRopeAxial2dHeads   = 16;
inline constexpr int kRopeAxial2dThreads = 128;

// theta^(-2*i/32) for i in [0,16), computed on the host.
struct RopeAxial2dFrequencies {
    float value[16];
};

__global__ void __launch_bounds__(kRopeAxial2dThreads)
    rope_axial_2d_kernel(const std::int32_t* __restrict__ positions, __nv_bfloat16* q,
                         __nv_bfloat16* k, std::int32_t tokens, std::int64_t q_token_stride,
                         std::int64_t k_token_stride, RopeAxial2dFrequencies frequencies) {
    const int token = static_cast<int>(blockIdx.x);
    const int pair  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    // A select chain keeps the parameter table out of local memory.
    float frequency = frequencies.value[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) {
        frequency = (pair & 15) == i ? frequencies.value[i] : frequency;
    }
    const int axis = pair < 16 ? 1 : 0;
    const float angle =
        static_cast<float>(positions[static_cast<std::int64_t>(axis) * tokens + token]) * frequency;
    float sine   = 0.0F;
    float cosine = 0.0F;
    sincosf(angle, &sine, &cosine);
    constexpr int kWarps = kRopeAxial2dThreads / 32;
    for (int head = warp; head < 2 * kRopeAxial2dHeads; head += kWarps) {
        const bool is_q    = head < kRopeAxial2dHeads;
        __nv_bfloat16* row = is_q
                                 ? q + static_cast<std::int64_t>(token) * q_token_stride + head * 64
                                 : k + static_cast<std::int64_t>(token) * k_token_stride +
                                       (head - kRopeAxial2dHeads) * 64;
        auto* data         = reinterpret_cast<__nv_bfloat162*>(row) + pair;
        const float2 x     = __bfloat1622float2(*data);
        *data = __floats2bfloat162_rn(x.x * cosine - x.y * sine, x.y * cosine + x.x * sine);
    }
}

} // namespace ninfer::ops
