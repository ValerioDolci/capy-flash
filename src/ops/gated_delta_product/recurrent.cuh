#pragma once

// Per-token Gated DeltaProduct step shared by every recurrent entry (decode, replay records,
// fold, short prefill), so that they publish the same bits for the same inputs.
//
// Decomposition: a CTA of 4 warps owns 16 value rows of one head (4 CTAs per head); a warp owns 4
// rows; a lane owns 4 consecutive key elements of each row. Every reduction is a full-warp
// butterfly, so each lane holds the same sum.

#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail::gated_delta_product {

inline constexpr int kKeyDim           = 128;
inline constexpr int kValueDim         = 64;
inline constexpr int kHouseholder      = 3;
inline constexpr int kRowsPerWarp      = 4;
inline constexpr int kWarps            = 4;
inline constexpr int kRowsPerTile      = kRowsPerWarp * kWarps;
inline constexpr int kTiles            = kValueDim / kRowsPerTile;
inline constexpr int kKeyPerLane       = kKeyDim / 32;
inline constexpr int kThreads          = kWarps * 32;
inline constexpr float kNormEps        = 1.0e-6F;
inline constexpr float kSoftplusLinear = 20.0F;

using State = float[kRowsPerWarp][kKeyPerLane];

__device__ __forceinline__ void load_key_lane(const __nv_bfloat16* base, int lane,
                                              float (&value)[kKeyPerLane]) {
    const uint2 bits = *reinterpret_cast<const uint2*>(base + lane * kKeyPerLane);
    const float2 lo  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits.x));
    const float2 hi  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits.y));
    value[0]         = lo.x;
    value[1]         = lo.y;
    value[2]         = hi.x;
    value[3]         = hi.y;
}

// x / sqrt(sum x^2 + 1e-6), times `scale`.
__device__ __forceinline__ void normalize_lane(float (&value)[kKeyPerLane], float scale) {
    float squares = 0.0F;
#pragma unroll
    for (int c = 0; c < kKeyPerLane; ++c) { squares = fmaf(value[c], value[c], squares); }
    squares         = warp_sum(squares);
    const float inv = rsqrtf(squares + kNormEps) * scale;
#pragma unroll
    for (int c = 0; c < kKeyPerLane; ++c) { value[c] *= inv; }
}

// g = -exp(A_log) * softplus(a + dt_bias), softplus linear above 20 as in the reference model.
__device__ __forceinline__ float log_decay(float a, float a_log, float dt_bias) {
    const float x        = a + dt_bias;
    const float softplus = x > kSoftplusLinear ? x : log1pf(expf(x));
    return -expf(a_log) * softplus;
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0F / (1.0F + expf(-x)); }

__device__ __forceinline__ void load_state(State& state, const float* rows, int lane) {
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const float4 v = *reinterpret_cast<const float4*>(rows + r * kKeyDim + lane * kKeyPerLane);
        state[r][0]    = v.x;
        state[r][1]    = v.y;
        state[r][2]    = v.z;
        state[r][3]    = v.w;
    }
}

__device__ __forceinline__ void store_state(const State& state, float* rows, int lane) {
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        *reinterpret_cast<float4*>(rows + r * kKeyDim + lane * kKeyPerLane) =
            make_float4(state[r][0], state[r][1], state[r][2], state[r][3]);
    }
}

__device__ __forceinline__ void decay(State& state, float g) {
    const float alpha = expf(g);
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
#pragma unroll
        for (int c = 0; c < kKeyPerLane; ++c) { state[r][c] *= alpha; }
    }
}

// S <- S + beta (v - S k) k^T on the warp's rows; value[r] is v at the warp's row r.
__device__ __forceinline__ void householder(State& state, const float (&key)[kKeyPerLane],
                                            const float (&value)[kRowsPerWarp], float beta) {
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        float dot = 0.0F;
#pragma unroll
        for (int c = 0; c < kKeyPerLane; ++c) { dot = fmaf(state[r][c], key[c], dot); }
        dot               = warp_sum(dot);
        const float delta = beta * (value[r] - dot);
#pragma unroll
        for (int c = 0; c < kKeyPerLane; ++c) { state[r][c] = fmaf(delta, key[c], state[r][c]); }
    }
}

// out[r] = S[r] . q for the warp's rows (every lane holds all four).
__device__ __forceinline__ void readout(const State& state, const float (&query)[kKeyPerLane],
                                        float (&out)[kRowsPerWarp]) {
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        float dot = 0.0F;
#pragma unroll
        for (int c = 0; c < kKeyPerLane; ++c) { dot = fmaf(state[r][c], query[c], dot); }
        out[r] = warp_sum(dot);
    }
}

} // namespace ninfer::ops::detail::gated_delta_product
