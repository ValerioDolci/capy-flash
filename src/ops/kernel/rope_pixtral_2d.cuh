#pragma once

// Implements: include/ninfer/ops/rope.h (rope_pixtral_2d)
// Match: BF16 Q/K [128,16,T], 4-byte-aligned data and token stride. One CTA owns one token; thread
// p of a 64-thread group owns feature pair p of a head, so two warps read one contiguous 256-byte
// head.

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kRopePixtral2dHeads   = 16;
inline constexpr int kRopePixtral2dThreads = 256;

// Per pair j: theta^(-2i/128) with i = 2j (row pairs, j < 32) or 2(j-32)+1 (column pairs).
struct RopePixtral2dFrequencies {
    float value[64];
};

__global__ void __launch_bounds__(kRopePixtral2dThreads)
    rope_pixtral_2d_kernel(const std::int32_t* __restrict__ positions, __nv_bfloat16* q,
                           __nv_bfloat16* k, std::int32_t tokens, std::int64_t q_token_stride,
                           std::int64_t k_token_stride, RopePixtral2dFrequencies frequencies) {
    const int token = static_cast<int>(blockIdx.x);
    const int pair  = static_cast<int>(threadIdx.x) & 63;
    const int group = static_cast<int>(threadIdx.x) >> 6;
    const int axis  = pair < 32 ? 0 : 1;
    const float angle =
        static_cast<float>(positions[static_cast<std::int64_t>(axis) * tokens + token]) *
        frequencies.value[pair];
    float sine   = 0.0F;
    float cosine = 0.0F;
    sincosf(angle, &sine, &cosine);
    constexpr int kGroups = kRopePixtral2dThreads / 64;
    for (int head = group; head < 2 * kRopePixtral2dHeads; head += kGroups) {
        const bool is_q    = head < kRopePixtral2dHeads;
        __nv_bfloat16* row = is_q ? q + static_cast<std::int64_t>(token) * q_token_stride + head * 128
                                  : k + static_cast<std::int64_t>(token) * k_token_stride +
                                        (head - kRopePixtral2dHeads) * 128;
        auto* data         = reinterpret_cast<__nv_bfloat162*>(row) + pair;
        const float2 x     = __bfloat1622float2(*data);
        *data = __floats2bfloat162_rn(x.x * cosine - x.y * sine, x.y * cosine + x.x * sine);
    }
}

} // namespace ninfer::ops
