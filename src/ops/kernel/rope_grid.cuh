#pragma once

// Implements: include/ninfer/ops/rope.h (rope_axial_2d, rope_pixtral_2d)
// Match: BF16 Q/K [D,16,T], D = Grid::kHeadDim (launcher/rope.h), 4-byte-aligned data and token
// stride. One CTA owns one token; thread p of a group of D / 2 threads owns feature pair p of the
// group's heads, so consecutive warps read and write one contiguous head.

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kRopeGridHeads = 16; // query heads, and as many key heads

template <typename Grid>
struct RopeGridFrequencies {
    float value[Grid::kFrequencies];
};

template <typename Grid>
__global__ void __launch_bounds__(Grid::kThreads)
    rope_grid_kernel(const std::int32_t* __restrict__ positions, __nv_bfloat16* q, __nv_bfloat16* k,
                     std::int32_t tokens, std::int64_t q_token_stride, std::int64_t k_token_stride,
                     RopeGridFrequencies<Grid> frequencies) {
    constexpr int kPairs    = Grid::kHeadDim / 2;
    constexpr int kPairBits = __builtin_ctz(kPairs);
    const int token         = static_cast<int>(blockIdx.x);
    const int pair          = static_cast<int>(threadIdx.x) & (kPairs - 1);
    const int group         = static_cast<int>(threadIdx.x) >> kPairBits;
    const int axis          = pair < kPairs / 2 ? Grid::kFirstAxis : 1 - Grid::kFirstAxis;
    const std::int64_t at   = static_cast<std::int64_t>(axis) * tokens + token;
    float angle;
    if constexpr (Grid::kFrequencies == kPairs) {
        angle = static_cast<float>(positions[at]) * frequencies.value[pair];
    } else {
        // Both halves of the pairs share the table: a select chain keeps it out of local memory.
        float frequency = frequencies.value[0];
#pragma unroll
        for (int i = 1; i < Grid::kFrequencies; ++i) {
            frequency = (pair & (Grid::kFrequencies - 1)) == i ? frequencies.value[i] : frequency;
        }
        angle = static_cast<float>(positions[at]) * frequency;
    }
    float sine   = 0.0F;
    float cosine = 0.0F;
    sincosf(angle, &sine, &cosine);
    constexpr int kGroups = Grid::kThreads / kPairs;
    for (int head = group; head < 2 * kRopeGridHeads; head += kGroups) {
        const bool is_q = head < kRopeGridHeads;
        __nv_bfloat16* row =
            is_q ? q + static_cast<std::int64_t>(token) * q_token_stride + head * Grid::kHeadDim
                 : k + static_cast<std::int64_t>(token) * k_token_stride +
                       (head - kRopeGridHeads) * Grid::kHeadDim;
        auto* data     = reinterpret_cast<__nv_bfloat162*>(row) + pair;
        const float2 x = __bfloat1622float2(*data);
        *data = __floats2bfloat162_rn(x.x * cosine - x.y * sine, x.y * cosine + x.x * sine);
    }
}

} // namespace ninfer::ops
