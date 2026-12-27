#pragma once
#include "ops/softmax_attention/dense/causal_cache/int8/tile_io.cuh"

namespace ninfer::ops::detail {

// The query rows of `TokenTile` columns of one KV head, rotated and quantized per 64-dimension
// group by the CTA's `Warps` warps: codes in the swizzled [rows][256] tile `codes`, the four group
// scales of a row in `scales`. Rows past `valid_tokens` are zero.
template <class Geometry, int TokenTile, int Warps>
__device__ __forceinline__ void int8_kv_store_query_rows(const __nv_bfloat16* q, int valid_tokens,
                                                         int kv_head, int warp, int lane,
                                                         std::int8_t* codes, float* scales) {
    constexpr int RowCount      = TokenTile * Geometry::GroupSize;
    constexpr int Wc            = Warps;
    constexpr int Groups        = kKVCacheInt8Groups;
    constexpr unsigned FullMask = 0xffffffffu;
    // All of a warp's Q rows are loaded before any is transformed: one memory round trip
    // instead of one per row.
    constexpr int RowsPerWarp = (RowCount + Wc - 1) / Wc;
    __nv_bfloat16 q_raw[RowsPerWarp][8];
#pragma unroll
    for (int i = 0; i < RowsPerWarp; ++i) {
        const int row = warp + i * Wc;
        int q_head    = 0;
        int token     = 0;
        if (row < RowCount) { causal_row_to_qt<Geometry>(row, kv_head, q_head, token); }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            q_raw[i][r] = (row < RowCount && token < valid_tokens)
                              ? q[causal_q_index<Geometry>(q_head, d, token)]
                              : __float2bfloat16(0.0f);
        }
    }
#pragma unroll
    for (int i = 0; i < RowsPerWarp; ++i) {
        const int row = warp + i * Wc;
        if (row >= RowCount) { continue; }
        float q_values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) { q_values[r] = __bfloat162float(q_raw[i][r]); }
        normalized_hadamard_d256_inplace(q_values, lane);

#pragma unroll
        for (int grp = 0; grp < Groups; ++grp) {
            const int d0    = grp * kKVCacheInt8Group + lane;
            const int d1    = d0 + 32;
            const float x0  = q_values[2 * grp];
            const float x1  = q_values[2 * grp + 1];
            float amax      = fmaxf(fabsf(x0), fabsf(x1));
            amax            = warp_max(amax, FullMask);
            const float qs  = amax > 0.0f ? amax / 127.0f : 0.0f;
            const float inv = qs > 0.0f ? 1.0f / qs : 0.0f;
            causal_store_query_code(codes, row, d0, kv_cache_int8_quant_code(x0, inv));
            causal_store_query_code(codes, row, d1, kv_cache_int8_quant_code(x1, inv));
            if (lane == 0) { scales[row * Groups + grp] = qs; }
        }
    }
}

} // namespace ninfer::ops::detail
