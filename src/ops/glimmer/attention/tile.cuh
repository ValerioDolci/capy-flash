#pragma once

// One warp's attention of 16 query rows over the keys of a shared-memory tile, for the kernels of
// Muse Glimmer's attention and of its drafter's.

#include "ops/common/math.cuh"
#include "ops/common/mma.cuh"
#include "ops/glimmer/attention/launch.h"

#include <cuda_bf16.h>

namespace ninfer::ops::detail::glimmer_tile {

inline constexpr int kWarp    = 32;
inline constexpr int D        = kGlimmerHeadDim;
inline constexpr int kTile    = kGlimmerTileKeys;
inline constexpr int kRow     = D + 8; // padded shared row: conflict-free ldmatrix
inline constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ float round_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ unsigned load_pair(const __nv_bfloat16* at) {
    return *reinterpret_cast<const unsigned*>(at);
}

// The online softmax of a warp's 16 query rows over `Keys` keys from `key0` of a tile: scales the
// scores x = q.k to log2 units, masks them by `visible(col, row)`, updates (m, l), leaves in alpha
// the factor of the sums taken under the old maximum and in pa the probabilities bf16(exp2(x - m))
// as MMA operands. Rows i = 0, 1 are this lane's rows g4 and g4 + 8.
template <int Keys, class Visible>
__device__ __forceinline__ void
tile_probabilities(float (&x)[Keys / 8][4], int key0, float c, const Visible& visible,
                   float (&m)[2], float (&l)[2], float (&alpha)[2], unsigned (&pa)[Keys / 16][4]) {
    const int q4 = threadIdx.x % 4;
    float top[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int nt = 0; nt < Keys / 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int col = key0 + nt * 8 + q4 * 2 + e % 2;
            x[nt][e]      = visible(col, e / 2) ? __fmul_rn(x[nt][e], c) : -INFINITY;
            top[e / 2]    = fmaxf(top[e / 2], x[nt][e]);
        }
    float shift[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        top[i]            = fmaxf(top[i], __shfl_xor_sync(0xffffffffU, top[i], 1));
        top[i]            = fmaxf(top[i], __shfl_xor_sync(0xffffffffU, top[i], 2));
        const float fresh = fmaxf(m[i], top[i]);
        shift[i]          = fresh == -INFINITY ? 0.0f : fresh;
        alpha[i]          = exp2_approx(__fsub_rn(m[i], shift[i]));
        m[i]              = fresh;
        l[i]              = __fmul_rn(l[i], alpha[i]);
    }
#pragma unroll
    for (int kc = 0; kc < Keys / 16; ++kc) {
        float p[2][4];
#pragma unroll
        for (int half = 0; half < 2; ++half)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                // The probability as it enters the product with v, and the normalizer from the
                // same rounded values.
                p[half][e] = round_bf16(exp2_approx(__fsub_rn(x[2 * kc + half][e], shift[e / 2])));
                l[e / 2]   = __fadd_rn(l[e / 2], p[half][e]);
            }
        pa[kc][0] = pack_bf16x2(p[0][0], p[0][1]);
        pa[kc][1] = pack_bf16x2(p[0][2], p[0][3]);
        pa[kc][2] = pack_bf16x2(p[1][0], p[1][1]);
        pa[kc][3] = pack_bf16x2(p[1][2], p[1][3]);
    }
}

// One warp's share of a tile for 16 query rows over `Keys` keys from `key0` of the tile: the scores
// q.k, their softmax and o += bf16(exp2(s - m)) . v.
template <int Keys, class Visible>
__device__ __forceinline__ void
tile_step(const unsigned (&qa)[D / 16][4], unsigned k_base, unsigned v_base, int key0, float c,
          const Visible& visible, float (&m)[2], float (&l)[2], float (&o)[D / 8][4]) {
    const int lane       = threadIdx.x % kWarp;
    float x[Keys / 8][4] = {};
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {
#pragma unroll
        for (int np = 0; np < Keys / 16; ++np) {
            const int key = key0 + np * 16 + (lane / 16) * 8 + lane % 8;
            const int d   = kk * 16 + ((lane / 8) % 2) * 8;
            unsigned b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, k_base + (key * kRow + d) * 2);
            mma_bf16(x[2 * np][0], x[2 * np][1], x[2 * np][2], x[2 * np][3], qa[kk][0], qa[kk][1],
                     qa[kk][2], qa[kk][3], b0, b1);
            mma_bf16(x[2 * np + 1][0], x[2 * np + 1][1], x[2 * np + 1][2], x[2 * np + 1][3],
                     qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b2, b3);
        }
    }
    float alpha[2];
    unsigned pa[Keys / 16][4];
    tile_probabilities<Keys>(x, key0, c, visible, m, l, alpha, pa);
#pragma unroll
    for (int nd = 0; nd < D / 8; ++nd) {
        o[nd][0] = __fmul_rn(o[nd][0], alpha[0]);
        o[nd][1] = __fmul_rn(o[nd][1], alpha[0]);
        o[nd][2] = __fmul_rn(o[nd][2], alpha[1]);
        o[nd][3] = __fmul_rn(o[nd][3], alpha[1]);
    }
#pragma unroll
    for (int kc = 0; kc < Keys / 16; ++kc)
#pragma unroll
        for (int np = 0; np < D / 16; ++np) {
            const int key = key0 + kc * 16 + ((lane / 8) % 2) * 8 + lane % 8;
            const int d   = np * 16 + (lane / 16) * 8;
            unsigned b0, b1, b2, b3;
            ldmatrix_x4_t(b0, b1, b2, b3, v_base + (key * kRow + d) * 2);
            mma_bf16(o[2 * np][0], o[2 * np][1], o[2 * np][2], o[2 * np][3], pa[kc][0], pa[kc][1],
                     pa[kc][2], pa[kc][3], b0, b1);
            mma_bf16(o[2 * np + 1][0], o[2 * np + 1][1], o[2 * np + 1][2], o[2 * np + 1][3],
                     pa[kc][0], pa[kc][1], pa[kc][2], pa[kc][3], b2, b3);
        }
}

} // namespace ninfer::ops::detail::glimmer_tile
