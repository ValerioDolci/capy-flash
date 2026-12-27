#pragma once

#include "ninfer/ops/glimmer_attention.h"

namespace ninfer::ops {

// Consecutive values of a head that share a scale, in K and in V.
inline constexpr std::int32_t kGlimmerK8v4KeyGroup   = 64;
inline constexpr std::int32_t kGlimmerK8v4ValueGroup = 16;

/**
 * Page-major K/V of one layer, K in INT8 and V in NVFP4, 64 positions per page: per position and
 * KV head 128 codes and two FP16 scales of K, 128 E2M1 codes and eight E4M3 scales of V, 204 bytes
 * instead of 512. The order of the codes within a row belongs to the Op; a page is moved as its
 * four rows of bytes.
 */
struct GlimmerK8v4PagedView {
    Tensor k_codes;      // U8 [D, 64, Hkv, pages]
    Tensor k_scales;     // FP16 [D/64, 64, Hkv, pages]
    Tensor v_codes;      // U8 [D/2, 64, Hkv, pages]
    Tensor v_scales;     // U8 [D/16, 64, Hkv, pages]
    Tensor block_tables; // I32 [logical_pages, rows]
};

/**
 * Op: glimmer_global_attention over pages with K in INT8 and V in NVFP4.
 *
 * Math / indexing:
 *   The call's k and v are stored first, per position and KV head without rotation of the head:
 *     K, group g of 64 consecutive values:
 *       s[g]    = FP16(max_i |k[64 g + i]| / 127)
 *       c[g, i] = round(k[64 g + i] / s[g]), to nearest even, within +-127, 0 where s[g] = 0
 *       k'      = c s
 *     V, group g of 16 consecutive values:
 *       s[g]    = E4M3(clamp(max_i |v[16 g + i]| / 6, 2^-9, 448)), 0 for a group of zeros
 *       c[g, i] = E2M1(v[16 g + i] / s[g]), to nearest even, saturating at 6
 *       v'      = c s  (exact)
 *   the group codecs of the engine's INT8 and NVFP4 KV caches. The attention is the formula of
 *   glimmer_global_attention with k' and v' of the pages at every visible key, the call's own keys
 *   included.
 *
 * Logical shapes, supported domain, envelope:
 *   As glimmer_global_attention, with |k| below 2^15 and |q . k| below 2^22, inside the FP16 of
 *   the products. The four planes are contiguous, their bases 16-byte aligned.
 *
 * Numeric:
 *   o and out are the semantic BF16 rounding points; v' enters the products exactly, k' and q
 *   rounded to FP16 like the probabilities. Within a batch of 128 consecutive keys the scores and
 *   the sums of the values accumulate in FP16, a score within a few 2^-11 of its value, below the
 *   rounding of k to INT8. Between batches the sums are FP32, in an order that depends on the
 *   query's visible keys and on the route's tokens alone, envelope.route_tokens or, at 0, T (at
 *   least T; above 16 with one row only), and is the same for up to 16 of them: calls with T <= 16
 *   give each query the same bits whatever the call's T, B or block boundaries, and so do the
 *   pieces of a longer call that carry its tokens. Other calls agree within the qualification
 *   criterion. The page bytes written by any call are the same in every case.
 *
 * Effects, workspace, execution:
 *   As glimmer_global_attention, without coordination words.
 */
void glimmer_global_attention_k8v4(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor* gate, const Tensor& positions,
                                   const Tensor& kv_table_rows, AttentionHeadGeometry geometry,
                                   float scale, const GlimmerK8v4PagedView& cache,
                                   GlimmerAttentionEnvelope envelope, WorkspaceArena& workspace,
                                   Tensor& out, cudaStream_t stream);

/** As glimmer_global_attention_workspace_bytes, for every envelope.route_tokens. */
[[nodiscard]] std::size_t
glimmer_global_attention_k8v4_workspace_bytes(AttentionHeadGeometry geometry,
                                              GlimmerAttentionEnvelope envelope, std::int32_t batch,
                                              std::int32_t min_tokens, std::int32_t max_tokens);

} // namespace ninfer::ops
