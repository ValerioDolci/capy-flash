#pragma once

#include "ops/softmax_attention/common/causal_tile_io.cuh"
#include "ops/kv_cache/hadamard_d256.cuh"

namespace ninfer::ops::detail {

__device__ __forceinline__ void causal_store_partial_pair(float* target, float a, float b) {
    *reinterpret_cast<float2*>(target) = make_float2(a, b);
}

template <class G>
__device__ __forceinline__ void causal_store_output_pair(__nv_bfloat16* out, int head, int d,
                                                         int token, float a, float b) {
    *reinterpret_cast<unsigned*>(out + causal_q_index<G>(head, d, token)) = pack_bf16x2(a, b);
}

__device__ __forceinline__ void causal_store_output(__nv_bfloat16* out, float value) {
    *out = __float2bfloat16(value);
}

// A warp converts one normalized row from the represented rotated V coordinates.
template <class G>
__device__ __forceinline__ void
causal_store_inverse_rotated_row(const float* row, __nv_bfloat16* out, int head, int token) {
    static_assert(G::kHeadDim == kCausalHeadDim);
    const int lane = threadIdx.x & 31;
    float values[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) values[r] = row[lane + 32 * r];
    normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
    for (int r = 0; r < 8; ++r)
        causal_store_output(out + causal_q_index<G>(head, lane + 32 * r, token), values[r]);
}

// The end of a grouped kernel: lane 0 of each of the first RowTiles warps stores the running
// maximum and sum of its two rows (gid and gid + 8 of the warp's 16-row tile), and every warp its
// slice of the unnormalized output accumulators, at this split's partial slots.
template <class Geometry, int RowTiles, int PVNtPerWarp>
__device__ __forceinline__ void
causal_grouped_store_partials(const float (&acc)[PVNtPerWarp][4], float m0, float l0, float m1,
                              float l1, int warp, int lid, int gid, int tile_tokens, int kv_head,
                              int partial_begin, int split, int partial_width, float* partial_acc,
                              float* partial_m, float* partial_l) {
    if (warp < RowTiles && lid == 0) {
        const int row0 = warp * 16 + gid;
        const int row1 = row0 + 8;
        if (row0 < tile_tokens * Geometry::GroupSize) {
            int q_head = 0;
            int token  = 0;
            causal_row_to_qt<Geometry>(row0, kv_head, q_head, token);
            partial_m[causal_stat_index<Geometry>(q_head, partial_begin + token, split,
                                                  partial_width)] = m0;
            partial_l[causal_stat_index<Geometry>(q_head, partial_begin + token, split,
                                                  partial_width)] = l0;
        }
        if (row1 < tile_tokens * Geometry::GroupSize) {
            int q_head = 0;
            int token  = 0;
            causal_row_to_qt<Geometry>(row1, kv_head, q_head, token);
            partial_m[causal_stat_index<Geometry>(q_head, partial_begin + token, split,
                                                  partial_width)] = m1;
            partial_l[causal_stat_index<Geometry>(q_head, partial_begin + token, split,
                                                  partial_width)] = l1;
        }
    }

#pragma unroll
    for (int n = 0; n < PVNtPerWarp; ++n) {
        const int consumer_tile     = warp % RowTiles;
        const int consumer_slice    = warp / RowTiles;
        const int consumer_row_base = consumer_tile * 16;
        const int d0                = (consumer_slice * PVNtPerWarp + n) * 8 + 2 * lid;
        const int row0              = consumer_row_base + gid;
        const int row1              = row0 + 8;
        if (row0 < tile_tokens * Geometry::GroupSize) {
            int q_head = 0;
            int token  = 0;
            causal_row_to_qt<Geometry>(row0, kv_head, q_head, token);
            const auto dst = causal_partial_index<Geometry>(q_head, d0, partial_begin + token,
                                                            split, partial_width);
            causal_store_partial_pair(partial_acc + dst, acc[n][0], acc[n][1]);
        }
        if (row1 < tile_tokens * Geometry::GroupSize) {
            int q_head = 0;
            int token  = 0;
            causal_row_to_qt<Geometry>(row1, kv_head, q_head, token);
            const auto dst = causal_partial_index<Geometry>(q_head, d0, partial_begin + token,
                                                            split, partial_width);
            causal_store_partial_pair(partial_acc + dst, acc[n][2], acc[n][3]);
        }
    }
}

} // namespace ninfer::ops::detail
