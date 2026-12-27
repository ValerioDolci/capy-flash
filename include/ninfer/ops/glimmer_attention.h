#pragma once

// Ops of grouped-query softmax attention over per-head RMS-normalized q and k: the preparation of
// q and k (unweighted norm, scale of q, BF16 rounding, optional split-half rotation), causal
// attention over a cyclic window of keys, and causal attention over page-major paged keys.
//
// Common notation: bf16(x) rounds to nearest even, f32(x) is the exact FP32 value of a stored
// input, fl32(x) is the FP32 rounding of an exact product. Axes are in ne order (innermost
// first). C = T * B columns: T columns per batch row, B batch rows.

#include "ninfer/ops/attention_geometry.h"

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * Op: per-head unweighted RMS norm of q and k, scale of q, BF16 rounding, optional split-half
 * (neox) rotary embedding.
 *
 * Math / indexing:
 *   For column c, query head h and KV head g:
 *     n_q[:,h,c] = f32(q_in[:,h,c]) / sqrt(mean_d f32(q_in[d,h,c])^2 + eps)
 *     n_k[:,g,c] = f32(k_in[:,g,c]) / sqrt(mean_d f32(k_in[d,g,c])^2 + eps)
 *     q1[:,h,c]  = bf16(n_q[:,h,c] * q_scale)
 *     k1[:,g,c]  = bf16(n_k[:,g,c])
 *   With rotation (inv_freq not empty), for pair i < D/2 at position p = positions[c] and x1 each
 *   of q1[:,h,c] and k1[:,g,c]:
 *     phi          = fl32(f32(p) * f32(inv_freq[i]))
 *     out[i]       = bf16(x1[i] cos(phi) - x1[i + D/2] sin(phi))
 *     out[i + D/2] = bf16(x1[i + D/2] cos(phi) + x1[i] sin(phi))
 *   Without rotation (inv_freq empty): q_out = q1 and k_out = k1.
 *
 * Logical shapes:
 *   q_in  BF16 [D,Hq,C]  and k_in BF16 [D,Hkv,C]: contiguous head vectors and heads within a
 *         column, any column stride (row views of a projection output).
 *   q_out BF16 [D,Hq,C]  and k_out BF16 [D,Hkv,C], contiguous.
 *   positions device I32 [C], contiguous. inv_freq FP32 [D/2] contiguous, or an empty Tensor
 *   (data == nullptr) for no rotation.
 *
 * Supported domain:
 *   D = 128; (Hq, Hkv) in {(16, 1), (32, 2)}; C >= 1; eps > 0 and q_scale > 0, both finite;
 *   positions >= 0. Base addresses and column strides of q_in and k_in are 16-byte aligned.
 *
 * Numeric:
 *   q1 and k1 are semantic BF16 rounding points, as is the output. The norm, the scale and the
 *   rotation are evaluated in at least FP32, and cos and sin of the FP32 angle phi are accurate
 *   FP32 values for every phi (no table, no reduced-range approximation). A value whose
 *   higher-precision result lies within FP32 evaluation error of a BF16 rounding midpoint may
 *   round either way; for the rotation that error scales with |x1[i] cos| + |x1[i + D/2] sin|,
 *   so an output that cancels far below its terms may differ from the rounded exact value by
 *   more than one BF16 step. Every column has the same bits whatever C. Non-finite inputs are
 *   outside the domain.
 *
 * Effects:
 *   q_out and k_out are completely overwritten; inputs are unchanged. Outputs do not overlap the
 *   inputs or each other.
 *
 * Workspace:
 *   None.
 *
 * Execution:
 *   Positions are read on the device. With fixed tensor views the call is CUDA Graph capturable
 *   and replays for any valid positions.
 */
void glimmer_qk_prep(const Tensor& q_in, const Tensor& k_in, const Tensor& positions,
                     const Tensor& inv_freq, float q_scale, float eps, Tensor& q_out, Tensor& k_out,
                     cudaStream_t stream);

/**
 * Cyclic BF16 K/V of one layer: absolute position x lives at slot x mod capacity. `arrivals` is
 * the caller's I32 coordination state of calls with per-query bits (see the Ops): zero before one,
 * zero again after it; calls sharing it run in stream order.
 */
struct GlimmerRingView {
    Tensor k;                   // BF16 [D, padded_capacity, Hkv, lanes]
    Tensor v;                   // BF16 [D, padded_capacity, Hkv, lanes]
    std::uint32_t capacity = 0; // positions held by the ring (<= padded_capacity)
    Tensor arrivals;            // I32 [n], contiguous
};

/**
 * Op: causal grouped-query softmax attention over a sliding window of keys held in a cyclic
 * BF16 K/V ring, optional elementwise sigmoid output gate; appends the call's K/V to the ring.
 *
 * Math / indexing:
 *   Per batch row b and column t the absolute position is p = positions[t,b] = L_b + t, where
 *   L_b = positions[0,b] is the number of keys already written for that row. Query head h reads
 *   KV head g = floor(h / (Hq/Hkv)). The visible keys of the query are the positions
 *   s in [max(0, p - window + 1), p]: s < L_b from ring lane lanes[b] at slot s mod capacity,
 *   L_b <= s <= p from column s - L_b of this call's k/v. For each visible s:
 *     logit(s)     = scale * dot(f32(q[:,h,t,b]), f32(k[:,g,s]))
 *     prob(s)      = exp(logit(s) - max_x logit(x)) / sum_x exp(logit(x) - max_x logit(x))
 *     o[:,h,t,b]   = bf16(sum_s prob(s) * f32(v[:,g,s]))
 *     out[:,h,t,b] = o[:,h,t,b]                                     without gate
 *     out[:,h,t,b] = bf16(f32(o[:,h,t,b]) * sigmoid(f32(gate[:,h,t,b])))   with gate
 *   sigmoid is the arithmetic of ops::sigmoid_mul applied to o: a gated call equals the ungated
 *   call followed by sigmoid_mul(gate, out) bit for bit. Ring rows are read before this call's
 *   append, so a prefill split into blocks of any size and token-by-token decode define the same
 *   values.
 *
 * Logical shapes:
 *   q, out BF16 [D,Hq,T,B], contiguous. k, v BF16 [D,Hkv,T,B] and gate (nullptr, or BF16
 *   [D,Hq,T,B]): contiguous head vectors and heads within a column, any column and row strides.
 *   positions device I32 [T,B] and lanes device I32 [B], contiguous; positions are sequential
 *   within each row. ring.k and ring.v BF16 [D, padded_capacity, Hkv, lane capacity] with
 *   contiguous head vectors and 16-byte aligned rows. With T <= 16, ring.arrivals I32 with at
 *   least T * B * Hkv elements, contiguous, all zero.
 *
 * Supported domain:
 *   D = 128; (Hq, Hkv) in {(16, 1), (32, 2)}; window = 2048; ring.capacity >= window + 15;
 *   B in 1..8 with T <= 16, or B = 1 with any T >= 1; scale finite and > 0. Base addresses and
 *   strides of k, v and gate are 16-byte aligned.
 *
 * Numeric:
 *   o and out are the semantic BF16 rounding points. logits, the maximum, the exponentials and
 *   the normalizer are evaluated in at least FP32; the operands of the products (for example
 *   prob as a BF16 operand of the product with v) are implementation choices covered by the
 *   qualification criterion. Calls with T <= 16 give each query the same bits whatever the
 *   call's T, B or block boundaries (a split prefill or a verification round equals token-by-token
 *   decode bit for bit). Longer calls agree with them within the qualification criterion; equal
 *   calls always give equal bits. The ring contents written by any call are the same bits in every
 *   case. Non-finite inputs are outside the domain.
 *
 * Effects:
 *   out is completely overwritten. For every b, ring lane lanes[b] receives k/v of positions
 *   max(L_b, L_b + T - capacity) .. L_b + T - 1 at slot x mod capacity; the attention reads the
 *   ring before that write. No other ring byte is read or written. With T <= 16, ring.arrivals
 *   is read and written and is all zero again when the call completes. Inputs are unchanged.
 *   Inputs, out, ring planes, arrivals and workspace are pairwise non-overlapping. The caller
 *   guarantees that the rows max(0, L_b - window + 1) .. L_b - 1 are populated and that batch
 *   rows use distinct lanes.
 *
 * Workspace:
 *   Caller-owned arena of at least glimmer_local_attention_workspace_bytes for the call's
 *   geometry, B and T; used only for the duration of the call on `stream`.
 *
 * Execution:
 *   Positions and lanes are read on the device; there is no host envelope. With fixed tensor
 *   views the call is CUDA Graph capturable and replays for any valid positions. Calls sharing
 *   ring.arrivals are ordered on one stream.
 */
void glimmer_local_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor* gate,
                             const Tensor& positions, const Tensor& lanes,
                             AttentionHeadGeometry geometry, float scale, std::int32_t window,
                             const GlimmerRingView& ring, WorkspaceArena& workspace, Tensor& out,
                             cudaStream_t stream);

/**
 * Transient capacity sufficient for every T in [min_tokens, max_tokens] at the exact batch size.
 * Invalid geometry, batch or interval throws.
 */
[[nodiscard]] std::size_t glimmer_local_attention_workspace_bytes(AttentionHeadGeometry geometry,
                                                                  std::int32_t batch,
                                                                  std::int32_t min_tokens,
                                                                  std::int32_t max_tokens);

/** Page-major BF16 K/V of one layer, 64 positions per page; `arrivals` as GlimmerRingView. */
struct GlimmerPagedView {
    Tensor k_pages;      // BF16 [D, 64, Hkv, pages]
    Tensor v_pages;      // BF16 [D, 64, Hkv, pages]
    Tensor block_tables; // I32 [logical_pages, rows]
    Tensor arrivals;     // I32 [n], contiguous
};

/**
 * Host promise on the batch maximum of p + 1, as CausalAttentionExecutionEnvelope. `route_tokens`:
 * when a call with T > 16 is a piece of a longer one whose bits it must give, the T of that one (0:
 * the call's own). An Op whose calls take routes with bits of their own by T chooses by it.
 */
struct GlimmerAttentionEnvelope {
    std::uint32_t min_visible_keys = 0;
    std::uint32_t max_visible_keys = 0;
    std::uint32_t route_tokens     = 0;
};

/**
 * The most tokens per row of a glimmer_global_attention call with per-query bits (the bits of
 * one-token calls), by the envelope's max_visible_keys; longer calls have bits of their own.
 */
[[nodiscard]] constexpr std::int32_t glimmer_query_bits_tokens(std::uint32_t max_visible_keys) {
    return max_visible_keys >= 32768 ? 320 : 16;
}

/**
 * Op: causal grouped-query softmax attention over page-major BF16 paged K/V, optional
 * elementwise sigmoid output gate; appends the call's K/V to the pages.
 *
 * Math / indexing:
 *   The formula of glimmer_local_attention with visible keys s in [0, p]. Position s of batch row
 *   b lives at offset s mod 64 of page block_tables[floor(s / 64), kv_table_rows[b]]. The call's
 *   own positions L_b .. p are this call's k/v.
 *
 * Logical shapes:
 *   q, out, k, v, gate and positions as glimmer_local_attention; kv_table_rows device I32 [B],
 *   contiguous. cache.k_pages and cache.v_pages BF16 [D, 64, Hkv, pages] with contiguous head
 *   vectors and 16-byte aligned rows; cache.block_tables I32 [logical pages, rows]. With
 *   per-query bits (Numeric), cache.arrivals I32 with at least min(T, 16) * B * Hkv elements,
 *   contiguous, all zero.
 *
 * Supported domain:
 *   D = 128; (Hq, Hkv) in {(16, 1), (32, 2)}; 1 <= envelope.min_visible_keys <=
 *   envelope.max_visible_keys <= 1048576; B in 1..8 with T <= 16, or B = 1 with any T >= 1;
 *   scale finite and > 0. Base addresses and strides of k, v and gate are 16-byte aligned.
 *
 * Numeric:
 *   As glimmer_local_attention, but the calls that give each query the same bits whatever the
 *   call's T, B or block boundaries are those of up to n tokens per row, n =
 *   glimmer_query_bits_tokens(envelope.max_visible_keys), except the pieces with T > 16 of a call
 *   of more (envelope.route_tokens > n), which have its bits.
 *
 * Effects:
 *   out is completely overwritten. Every position L_b .. L_b + T - 1 is written through table row
 *   kv_table_rows[b]; the attention observes the written rows. No other page byte is written and
 *   no page byte beyond the visible rows is read. cache.arrivals is all zero again when a call
 *   with per-query bits completes. Inputs are unchanged. Inputs, out, page planes, tables,
 *   arrivals and workspace are pairwise non-overlapping. The caller guarantees that rows
 *   0 .. L_b - 1 are populated, that the pages of the written positions are mapped, that batch
 *   rows use distinct table rows, and that max_b(p + 1) over the call lies within the envelope.
 *
 * Workspace:
 *   Caller-owned arena of at least glimmer_global_attention_workspace_bytes for the call's
 *   geometry, envelope, B and T; used only for the duration of the call on `stream`.
 *
 * Execution:
 *   Positions and table rows are read on the device. The envelope is a host launch and workspace
 *   promise, not a mask. With fixed tensor views, calls with T <= 16 remain CUDA Graph
 *   update-compatible across valid envelopes and replay for any positions within the captured
 *   envelope. Calls sharing cache.arrivals are ordered on one stream.
 */
void glimmer_global_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor* gate,
                              const Tensor& positions, const Tensor& kv_table_rows,
                              AttentionHeadGeometry geometry, float scale,
                              const GlimmerPagedView& cache, GlimmerAttentionEnvelope envelope,
                              WorkspaceArena& workspace, Tensor& out, cudaStream_t stream);

/**
 * Transient capacity sufficient for every T in [min_tokens, max_tokens] at the exact batch size
 * and envelope. Invalid geometry, envelope, batch or interval throws.
 */
[[nodiscard]] std::size_t
glimmer_global_attention_workspace_bytes(AttentionHeadGeometry geometry,
                                         GlimmerAttentionEnvelope envelope, std::int32_t batch,
                                         std::int32_t min_tokens, std::int32_t max_tokens);

} // namespace ninfer::ops
