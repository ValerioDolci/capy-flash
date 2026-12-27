#pragma once
#include "ops/softmax_attention/dense/causal_cache/int8/tile_io.cuh"

#include "ops/kv_cache/append/kernel.cuh"
#include "ops/softmax_attention/common/causal_partition.h"
#include "ops/softmax_attention/common/causal_softmax.cuh"
#include "ops/softmax_attention/dense/causal_cache/int8/query_rows.cuh"
#include "ops/softmax_attention/dense/causal_cache/int8/schedule.cuh"

namespace ninfer::ops::detail {

// Bytes 0 and 1 (High: 2 and 3) of `codes`, each a V code plus 128, times their FP16 scale.
// 0x6600 | u is 1536 + u in FP16, so the code is exact and the product is rounded once: the value
// of rounding FP32 code * scale to FP16.
template <bool High>
__device__ __forceinline__ unsigned int8_kv_decode_pair(unsigned codes, __half2 scale) {
    constexpr unsigned kMinus1664 = 0xe680e680u;
    const unsigned biased         = __byte_perm(codes, 0x66u, High ? 0x4342u : 0x4140u);
    const __half2 value           = __hmul2(__hadd2(reinterpret_cast<const __half2&>(biased),
                                                    reinterpret_cast<const __half2&>(kMinus1664)),
                                            scale);
    return reinterpret_cast<const unsigned&>(value);
}

// Grouped attention for more columns than one tile of the grouped kernel: one CTA per (KV head,
// split) serves all of them, so the K/V are read once, and it fills an SM.
//
// Every tile of 16 query rows has two warps, one per half of the head dimensions: each computes
// that half of the scores and of P x V, so every warp has the same tensor work. The rounds of the
// key loop overlap the steps of four key tiles. In round r, while the K codes of tile r + 3 load,
//   the first warp of a row tile adds P x V of tile r, then its half of the scores of tile r + 2,
//     whose sums it leaves in shared memory; then it decodes V codes of tile r + 1 to FP16 and
//     loads the ones of tile r + 2 into registers;
//   the second warp takes the sums of tile r + 1, adds its half of the scores, writes the
//     probabilities, and adds P x V of tile r.
// So the tensor cores work through the loads and the softmax, and a round has one barrier. The
// query codes stay in registers.
//
// A row goes through the arithmetic of the grouped kernel in the same order (key tiles of 32 from
// the split's first key, the four 64-dimension groups of a score in turn), so its partials have the
// same bits.
template <class Geometry, class Schedule, bool MultiBatch, bool Masked, class CacheInput>
__launch_bounds__(Schedule::kThreads, 1) __global__ void int8_kv_wide_mma_kernel(
    const __nv_bfloat16* q, CacheInput input, const std::int32_t* pos,
    typename Int8KvCacheView<CacheInput::writes_cache>::Code* cache_k_i8,
    typename Int8KvCacheView<CacheInput::writes_cache>::Code* cache_v_i8,
    typename Int8KvCacheView<CacheInput::writes_cache>::KeyScale* cache_k_scale,
    typename Int8KvCacheView<CacheInput::writes_cache>::ValueScale* cache_v_scale,
    const std::int32_t* block_tables, const std::int32_t* valid_columns,
    const std::int32_t* table_rows, std::int32_t table_stride, std::int32_t full_width,
    std::int32_t logical_capacity, CausalKvPartition partition, float scale, float* partial_acc,
    float* partial_m, float* partial_l) {
    constexpr int TokenTile     = Schedule::kTokenTile;
    constexpr int Wc            = Schedule::kWarps;
    constexpr int Threads       = Schedule::kThreads;
    constexpr int RowTiles      = Schedule::kRowTiles;
    constexpr int Br            = RowTiles * 16;
    constexpr int Bc            = Schedule::kKeyRows;
    constexpr int KeyTiles      = Schedule::kKeyTiles;
    constexpr int D             = 256;
    constexpr int DB16          = D / 2;
    constexpr int Groups        = kKVCacheInt8Groups;
    constexpr int GroupKc       = kKVCacheInt8Group / 32;
    constexpr int QKNt          = Bc / 8;
    constexpr int PVKs          = Bc / 16;
    constexpr int HalfGroups    = Groups / 2;
    constexpr int HalfBlocks    = D / 16 / 2;    // of 16 value dimensions
    constexpr int Chunks        = Bc * (D / 16); // of 16 codes, in a tile of K or V
    constexpr int LoadChunks    = (Chunks + Threads - 1) / Threads;           // of K a thread
    constexpr int ValueChunks   = (Chunks + Threads / 2 - 1) / (Threads / 2); // of V
    constexpr float Log2E       = kLog2E;
    constexpr unsigned FullMask = 0xffffffffu;
    static_assert(TokenTile * Geometry::GroupSize == Br && Wc == 2 * RowTiles);

    // Until the first round the half scores hold the query codes and the probabilities their
    // scales.
    extern __shared__ __align__(16) std::int8_t arena[];
    std::int8_t* k_s = arena;
    __half* v_s      = reinterpret_cast<__half*>(k_s + Schedule::kKeyBytes);
    float* half_s    = reinterpret_cast<float*>(k_s + Schedule::kKeyBytes + Schedule::kValueBytes);
    __half* p_s      = reinterpret_cast<__half*>(half_s + 2 * Br * Bc);
    __nv_bfloat16* q_b16 = reinterpret_cast<__nv_bfloat16*>(half_s);
    float* q_scale_s     = reinterpret_cast<float*>(p_s);
    __shared__ float alpha_s[2][Br];
    __shared__ __align__(16) __half k_scale_s[KeyTiles][Bc * Groups];

    const int kv_head = static_cast<int>(blockIdx.x);
    // Splits are the slowest grid axis, as in the grouped kernel.
    const int split       = static_cast<int>(blockIdx.z);
    const int batch       = MultiBatch ? static_cast<int>(blockIdx.y) : 0;
    const int split_count = static_cast<int>(gridDim.z);
    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const bool second     = warp >= RowTiles; // of the two warps of its row tile

    int valid_tokens = full_width;
    if constexpr (Masked) { valid_tokens = max(0, min(valid_columns[batch], full_width)); }
    if constexpr (MultiBatch) {
        const std::int64_t column_base = static_cast<std::int64_t>(batch) * full_width;
        const std::int64_t stat_base   = column_base * Geometry::QHeads * split_count;
        q += static_cast<std::int64_t>(D) * Geometry::QHeads * column_base;
        pos += column_base;
        if constexpr (CacheInput::writes_cache) {
            input.k += static_cast<std::int64_t>(D) * Geometry::KVHeads * column_base;
            input.v += static_cast<std::int64_t>(D) * Geometry::KVHeads * column_base;
        }
        partial_acc += D * stat_base;
        partial_m += stat_base;
        partial_l += stat_base;
    }
    const int last_pos  = pos[full_width - 1];
    const int table_row = table_rows == nullptr ? 0 : table_rows[batch];
    const std::int32_t* block_table =
        block_tables + static_cast<std::int64_t>(table_row) * table_stride;

    if (valid_tokens == 0) return; // Merge writes exact zero for masked columns.
    if (pos[0] < 0 || last_pos < 0 || last_pos >= logical_capacity) return;
    const int window = last_pos + 1;
    const int rows   = full_width * Geometry::GroupSize;
    const auto owned = causal_split_share(partition, window, split);
    if (owned.begin >= window) {
        // Idle split of this row: an empty softmax for the merge (see the grouped kernel).
        if (split < partition.bound(window)) {
            for (int row = tid; row < rows; row += Threads) {
                int q_head = 0;
                int token  = 0;
                causal_row_to_qt<Geometry>(row, kv_head, q_head, token);
                const auto index = causal_stat_index<Geometry>(q_head, token, split, full_width);
                partial_m[index] = -CUDART_INF_F;
                partial_l[index] = 0.0f;
            }
        }
        return;
    }
    const int split_start = owned.begin;
    const int split_end   = owned.end;
    const int key_blocks  = div_up(split_end - split_start, Bc);

    if constexpr (CacheInput::writes_cache) {
        // The split's new rows go into the cache before the split loads its keys.
        for (int token = warp; token < valid_tokens; token += Wc) {
            const int key = pos[token];
            if (key < split_start || key >= split_end) { continue; }
            kv_cache_append_full_i8_row<Geometry>(
                input.k, input.v, cache_k_i8, cache_v_i8, cache_k_scale, cache_v_scale, token,
                kv_head, block_table[key >> kPagedKVPageShift], key & kPagedKVPageMask, lane);
        }
        if (last_pos >= split_start && pos[0] < split_end) { __syncthreads(); }
    }

    const auto page_of = [&](int tile) {
        return tile < key_blocks ? block_table[(split_start + tile * Bc) >> kPagedKVPageShift] : 0;
    };
    // Rows of D codes from the KV head's first row of page 0 to the first key of a tile.
    const auto tile_row = [&](int tile, int page) {
        return static_cast<std::int64_t>(page) * (Geometry::KVHeads * kPagedKVPageSize) +
               ((split_start + tile * Bc) & kPagedKVPageMask);
    };
    // Starts loading the K codes and scales of key tile `tile`; keys past the split are zero. The
    // second warps take the chunks left over.
    const int load_id    = tid < Threads / 2 ? tid + Threads / 2 : tid - Threads / 2;
    const auto load_keys = [&](int buffer, int tile, int page) {
        if (tile < key_blocks) {
            const int keys         = split_end - (split_start + tile * Bc);
            const std::int64_t row = tile_row(tile, page);
            std::int8_t* k_i8      = k_s + buffer * Bc * D;
            if (load_id < Bc) {
                __half* to = &k_scale_s[buffer][load_id * Groups];
                if (load_id < keys) {
                    ninfer::ops::cp_async<8>(
                        to, &cache_k_scale[kv_cache_int8_quant_scale_index<Geometry>(0, kv_head, 0,
                                                                                     load_id) +
                                           row * Groups]);
                } else {
                    store_vec(to, make_int2(0, 0));
                }
            }
#pragma unroll
            for (int i = 0; i < LoadChunks; ++i) {
                const int chunk = load_id + i * Threads;
                if (chunk >= Chunks) { break; }
                const int key_l = chunk / (D / 16);
                const int dc    = chunk - key_l * (D / 16);
                std::int8_t* to = &k_i8[key_l * D + causal_swizzle(key_l, dc * 8) * 2];
                if (key_l < keys) {
                    ninfer::ops::cp_async<16>(
                        to, &cache_k_i8[kv_cache_int8_quant_code_index<Geometry>(0, kv_head,
                                                                                 dc * 16, key_l) +
                                        row * D]);
                } else {
                    store_vec(to, make_int4(0, 0, 0, 0));
                }
            }
        }
        ninfer::ops::cp_commit();
    };
    // The V codes of the lane's chunks of a key tile and their scales, on their way from the cache.
    // The first warps carry them.
    int4 v_codes[ValueChunks];
    __half v_scale[ValueChunks];
    const auto load_values = [&](int tile, int page) {
        const int keys         = split_end - (split_start + tile * Bc);
        const std::int64_t row = tile_row(tile, page);
#pragma unroll
        for (int i = 0; i < ValueChunks; ++i) {
            const int chunk = tid + i * (Threads / 2);
            const int key_l = chunk / (D / 16);
            const int dc    = chunk - key_l * (D / 16);
            if (chunk < Chunks && key_l < keys) {
                v_codes[i] = load_vec<int4>(&cache_v_i8[kv_cache_int8_quant_code_index<Geometry>(
                                                            0, kv_head, dc * 16, key_l) +
                                                        row * D]);
                v_scale[i] = cache_v_scale[kv_cache_int8_quant_scale_index<Geometry>(
                                               0, kv_head, dc * 16 / kKVCacheInt8Group, key_l) +
                                           row * Groups];
            } else {
                v_codes[i] = make_int4(0, 0, 0, 0);
                v_scale[i] = __ushort_as_half(0);
            }
        }
    };
    const auto store_values = [&](int buffer) {
        __half* v_tile = v_s + buffer * Bc * D;
#pragma unroll
        for (int i = 0; i < ValueChunks; ++i) {
            const int chunk = tid + i * (Threads / 2);
            if (chunk >= Chunks) { continue; }
            const int key_l     = chunk / (D / 16);
            const int dc        = chunk - key_l * (D / 16);
            const __half2 by    = __halves2half2(v_scale[i], v_scale[i]);
            const unsigned c[4] = {v_codes[i].x ^ 0x80808080u, v_codes[i].y ^ 0x80808080u,
                                   v_codes[i].z ^ 0x80808080u, v_codes[i].w ^ 0x80808080u};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                store_vec(&v_tile[key_l * D + causal_swizzle(key_l, dc * 16 + h * 8)],
                          make_int4(int8_kv_decode_pair<false>(c[2 * h], by),
                                    int8_kv_decode_pair<true>(c[2 * h], by),
                                    int8_kv_decode_pair<false>(c[2 * h + 1], by),
                                    int8_kv_decode_pair<true>(c[2 * h + 1], by)));
            }
        }
    };

    // The first tiles load while the query is transformed.
    int page[3]; // of the key tiles r + 2 to r + 4 of round r
#pragma unroll
    for (int i = 0; i < 3; ++i) { page[i] = page_of(i); }
#pragma unroll
    for (int tile = 0; tile < KeyTiles; ++tile) { load_keys(tile, tile, page[tile]); }
    if (!second) { load_values(0, page[0]); }

    int8_kv_store_query_rows<Geometry, TokenTile, Wc>(
        q, valid_tokens, kv_head, warp, lane, reinterpret_cast<std::int8_t*>(q_b16), q_scale_s);
    __syncthreads();

    const int gid = lane >> 2;
    const int lid = lane & 3;

    const int a_rowoff = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_coloff = (lane >> 4) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

    const int row_base = (second ? warp - RowTiles : warp) * 16;
    const int row0     = row_base + gid; // the rows of this lane: row0 and row0 + 8
    const bool in_use  = row_base < rows;
    const int group0   = second ? HalfGroups : 0; // first group and value block of the warp's half
    const int block0   = second ? HalfBlocks : 0;

    unsigned q_codes[HalfGroups * GroupKc][4];
#pragma unroll
    for (int kk = 0; kk < HalfGroups * GroupKc; ++kk) {
        const int col = (group0 * GroupKc + kk) * 16 + a_coloff;
        ldmatrix_x4(
            q_codes[kk][0], q_codes[kk][1], q_codes[kk][2], q_codes[kk][3],
            smem_addr(
                &q_b16[(row_base + a_rowoff) * DB16 + causal_swizzle(row_base + a_rowoff, col)]));
    }
    float q_scale[2][HalfGroups];
    int last_key[2] = {-1, -1}; // the last key each of the two rows sees in the split
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int row = row0 + 8 * half;
#pragma unroll
        for (int g = 0; g < HalfGroups; ++g) {
            q_scale[half][g] = q_scale_s[row * Groups + group0 + g];
        }
        int q_head = 0;
        int token  = 0;
        causal_row_to_qt<Geometry>(row, kv_head, q_head, token);
        if (row < rows) { last_key[half] = min(pos[token], split_end - 1); }
    }

    float acc[2 * HalfBlocks][4];
#pragma unroll
    for (int n = 0; n < 2 * HalfBlocks; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[n][i] = 0.0f; }
    }
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
    float l0 = 0.0f, l1 = 0.0f;
    ninfer::ops::cp_wait<KeyTiles - 1>();
    __syncthreads();

    // Probabilities of the key tile that starts at k0 for the warp's 16 rows from their scores, and
    // the step of their running maximum and sum.
    const auto add_probabilities = [&](float (&score)[QKNt][4], int parity, int k0) {
        __half* p_tile = p_s + (parity * Br + row_base) * Bc;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { score[nt][i] *= scale; }
        }
        if (k0 + Bc - 1 > min(last_key[0], last_key[1])) {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const int key = k0 + nt * 8 + 2 * lid;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (key + (i & 1) > last_key[i >> 1]) { score[nt][i] = -CUDART_INF_F; }
                }
            }
        }
        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
            bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
        }
        bm0 = warp_max<4>(bm0, FullMask);
        bm1 = warp_max<4>(bm1, FullMask);

        const float nm0    = fmaxf(m0, bm0);
        const float nm1    = fmaxf(m1, bm1);
        const float alpha0 = (m0 == -CUDART_INF_F) ? 0.0f : causal_exp_difference(m0, nm0, Log2E);
        const float alpha1 = (m1 == -CUDART_INF_F) ? 0.0f : causal_exp_difference(m1, nm1, Log2E);
        // A row without a visible key so far: every difference below stays -inf.
        const float from0 = fmaxf(nm0, -CUDART_NORM_HUGE_F);
        const float from1 = fmaxf(nm1, -CUDART_NORM_HUGE_F);

        float bl0 = 0.0f, bl1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const int col   = nt * 8 + 2 * lid;
            const float p00 = causal_exp_difference(score[nt][0], from0, Log2E);
            const float p01 = causal_exp_difference(score[nt][1], from0, Log2E);
            const float p10 = causal_exp_difference(score[nt][2], from1, Log2E);
            const float p11 = causal_exp_difference(score[nt][3], from1, Log2E);
            bl0 += p00 + p01;
            bl1 += p10 + p11;
            // Two adjacent columns in one word: the swizzle moves groups of eight.
            store_vec(&p_tile[gid * Bc + causal_probability_swizzle<Bc>(gid, col)],
                      pack_f16x2(p00, p01));
            store_vec(&p_tile[(gid + 8) * Bc + causal_probability_swizzle<Bc>(gid + 8, col)],
                      pack_f16x2(p10, p11));
        }
        bl0 = warp_sum<4>(bl0, FullMask);
        bl1 = warp_sum<4>(bl1, FullMask);

        l0 = l0 * alpha0 + bl0;
        l1 = l1 * alpha1 + bl1;
        m0 = nm0;
        m1 = nm1;
        if (lid == 0) {
            alpha_s[parity][row0]     = alpha0;
            alpha_s[parity][row0 + 8] = alpha1;
        }
    };

    // The warp's half of the scores of the key tile that starts at k0: the first warp of a row tile
    // starts the sums, the second one ends them.
    const auto add_scores = [&](int buffer, int parity, int k0) {
        const __nv_bfloat16* k_b16 = reinterpret_cast<const __nv_bfloat16*>(k_s + buffer * Bc * D);
        float4* sums = reinterpret_cast<float4*>(half_s + (parity * Br + row_base) * Bc);
        float score[QKNt][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (second) { sum = sums[nt * 32 + lane]; }
            score[nt][0] = sum.x;
            score[nt][1] = sum.y;
            score[nt][2] = sum.z;
            score[nt][3] = sum.w;
        }
#pragma unroll
        for (int g = 0; g < HalfGroups; ++g) {
            int c[QKNt][4];
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
#pragma unroll
                for (int i = 0; i < 4; ++i) { c[nt][i] = 0; }
            }
#pragma unroll
            for (int kk = g * GroupKc; kk < (g + 1) * GroupKc; ++kk) {
#pragma unroll
                for (int nt = 0; nt < QKNt; ++nt) {
                    const int brow = nt * 8 + b_rin;
                    const int col  = (group0 * GroupKc + kk) * 16 + b_koff;
                    unsigned bf[2];
                    ldmatrix_x2(bf[0], bf[1],
                                smem_addr(&k_b16[brow * DB16 + causal_swizzle(brow, col)]));
                    mma_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], q_codes[kk][0], q_codes[kk][1],
                           q_codes[kk][2], q_codes[kk][3], bf[0], bf[1]);
                }
            }
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const __half* ks = &k_scale_s[buffer][(nt * 8 + 2 * lid) * Groups + group0 + g];
                const float ka   = __half2float(ks[0]);
                const float kb2  = __half2float(ks[Groups]);
                score[nt][0] += q_scale[0][g] * ka * static_cast<float>(c[nt][0]);
                score[nt][1] += q_scale[0][g] * kb2 * static_cast<float>(c[nt][1]);
                score[nt][2] += q_scale[1][g] * ka * static_cast<float>(c[nt][2]);
                score[nt][3] += q_scale[1][g] * kb2 * static_cast<float>(c[nt][3]);
            }
        }
        if (second) {
            add_probabilities(score, parity, k0);
        } else {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                sums[nt * 32 + lane] =
                    make_float4(score[nt][0], score[nt][1], score[nt][2], score[nt][3]);
            }
        }
    };

    // acc = alpha * acc + P x V of one key tile for the warp's rows and value blocks.
    const auto add_values = [&](int buffer, int parity) {
        const __half* v_tile = v_s + buffer * Bc * D;
        const __half* p_tile = p_s + (parity * Br + row_base) * Bc;
        const float alpha0   = alpha_s[parity][row0];
        const float alpha1   = alpha_s[parity][row0 + 8];
        // The running maximum of a long split hardly moves.
        if (__any_sync(FullMask, alpha0 != 1.0f || alpha1 != 1.0f)) {
#pragma unroll
            for (int n = 0; n < 2 * HalfBlocks; ++n) {
                acc[n][0] *= alpha0;
                acc[n][1] *= alpha0;
                acc[n][2] *= alpha1;
                acc[n][3] *= alpha1;
            }
        }
#pragma unroll
        for (int k = 0; k < PVKs; ++k) {
            unsigned pf[4];
            const int pcol = k * 16 + a_coloff;
            ldmatrix_x4(
                pf[0], pf[1], pf[2], pf[3],
                smem_addr(&p_tile[a_rowoff * Bc + causal_probability_swizzle<Bc>(a_rowoff, pcol)]));
            const int vrow = k * 16 + b_koff + b_rin;
#pragma unroll
            for (int b = 0; b < HalfBlocks; ++b) {
                unsigned vf[4];
                const int vcol = (block0 + b) * 16 + a_coloff;
                ldmatrix_x4_t(vf[0], vf[1], vf[2], vf[3],
                              smem_addr(&v_tile[vrow * D + causal_swizzle(vrow, vcol)]));
                mma_f16(acc[2 * b][0], acc[2 * b][1], acc[2 * b][2], acc[2 * b][3], pf[0], pf[1],
                        pf[2], pf[3], vf[0], vf[1]);
                mma_f16(acc[2 * b + 1][0], acc[2 * b + 1][1], acc[2 * b + 1][2], acc[2 * b + 1][3],
                        pf[0], pf[1], pf[2], pf[3], vf[2], vf[3]);
            }
        }
    };

    int newest = 0; // the K buffer of tile round + 2
    for (int round = -2; round < key_blocks; ++round) {
        const int older = newest == 0 ? KeyTiles - 1 : newest - 1;
        const int free  = older == 0 ? KeyTiles - 1 : older - 1;
        if (round >= 0) { load_keys(free, round + 3, page[1]); }
        if (second) {
            const int tile = round + 1;
            if (in_use) {
                if (tile >= 0 && tile < key_blocks) {
                    add_scores(older, tile & 1, split_start + tile * Bc);
                }
                if (round >= 0) { add_values(round & 1, round & 1); }
            }
        } else {
            const int tile = round + 2;
            if (in_use) {
                if (round >= 0) { add_values(round & 1, round & 1); }
                if (tile < key_blocks) { add_scores(newest, tile & 1, split_start + tile * Bc); }
            }
            if (round >= -1) {
                if (round + 1 < key_blocks) { store_values((round + 1) & 1); }
                load_values(tile, page[0]);
            }
        }
        ninfer::ops::cp_wait<0>();
        __syncthreads();
        newest  = free;
        page[0] = page[1];
        page[1] = page[2];
        page[2] = page_of(round + 5);
    }

    if (!in_use) { return; }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int row = row0 + 8 * half;
        if (row >= rows) { continue; }
        int q_head = 0;
        int token  = 0;
        causal_row_to_qt<Geometry>(row, kv_head, q_head, token);
        if (second && lid == 0) {
            const auto index = causal_stat_index<Geometry>(q_head, token, split, full_width);
            partial_m[index] = half == 0 ? m0 : m1;
            partial_l[index] = half == 0 ? l0 : l1;
        }
        float* target = partial_acc + causal_partial_index<Geometry>(q_head, block0 * 16 + 2 * lid,
                                                                     token, split, full_width);
#pragma unroll
        for (int n = 0; n < 2 * HalfBlocks; ++n) {
            *reinterpret_cast<float2*>(target + 8 * n) =
                make_float2(acc[n][2 * half], acc[n][2 * half + 1]);
        }
    }
}

} // namespace ninfer::ops::detail
