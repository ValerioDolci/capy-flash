#pragma once

// Ops of a block drafter whose block is wider than the DSpark drafter's (dspark_draft.h, at most 8
// columns) and that drafts for several sequences in one call: the non-causal attention of each
// row's block over a sliding window of its sequence's context cache, and the features and context
// K/V of the rows moved between the call's columns and the sequences' storage.
//
// Common notation: a call has B rows of W columns each; row b is the sequence lanes[b] (distinct,
// device I32 [B]). A per-sequence tensor has the sequence as its last axis.

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/dspark_draft.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * Op: non-causal block attention over a sliding context window, blocks of up to 16 columns
 *
 * Math: qkv BF16 [rows, W, B] holds per column the query heads [0, Hq D), the block keys
 * [Hq D, (Hq + Hkv) D) and values [(Hq + Hkv) D, (Hq + 2 Hkv) D) (already normed and rotated).
 * With P = frontiers[b], the query of column t of row b (position P + t) sees the cached positions
 * p with P + t - p < window, i.e. [max(0, P + t - window + 1), P), read from slot p mod capacity of
 * the cache of sequence lanes[b], and all W block keys of its row:
 *   out[:, h, t, b] = bf16(sum_j softmax_j(scale * f32(q_{h,t}) . f32(k_j)) f32(v_j)), head h
 *   reading KV head h / (Hq / Hkv). FP32 scores and sums; the weights enter the sums rounded to
 *   BF16, as in glimmer_attention.
 * A row has the same bits whatever B and the other rows.
 * Logical shapes: cache K and V BF16 [D, Hkv, >= capacity, sequences]; lanes device I32 [B] (null:
 * one row, sequence 0); frontiers device I32 [B]; out BF16 [Hq D, W, B] contiguous, overlapping no
 * input.
 * Supported domain: D = 128, 1 <= W <= 16, 1 <= B <= 8, Hq = 4 Hkv, window >= 2, capacity >= window
 * (no live slot reused).
 * Workspace: glimmer_sliding_block_attention_workspace_bytes(Hq, W, B).
 * Execution: stream ordered, capturable (lanes and frontiers read on the device).
 */
void glimmer_sliding_block_attention(const Tensor& qkv, std::int32_t query_heads,
                                     std::int32_t kv_heads, const DraftKVCacheView& cache,
                                     const Tensor* lanes, const Tensor& frontiers,
                                     std::int32_t window, float scale, WorkspaceArena& workspace,
                                     Tensor& out, cudaStream_t stream);
[[nodiscard]] std::size_t glimmer_sliding_block_attention_workspace_bytes(std::int32_t query_heads,
                                                                          std::int32_t block,
                                                                          std::int32_t rows = 1);

/**
 * Op: columns of several sequences' storage gathered into one call (the inverse of
 * scatter_bf16_batch, scatter.h)
 *
 * Math: out[:, j, b] = source[:, j, lanes[b]] for j < counts[b], +0 for the other j < W.
 * Logical shapes: source BF16 [D, >= W, sequences], out BF16 [D, W, B], lanes and counts device I32
 * [B]; all contiguous; out overlaps no input. Exact copies.
 * Supported domain: D % 8 == 0, W >= 1, B >= 1, 0 <= counts[b] <= W; base addresses 16-byte
 * aligned. Capturable (lanes and counts read on the device); no workspace.
 */
void glimmer_gather_columns(const Tensor& source, const Tensor& lanes, const Tensor& counts,
                            Tensor& out, cudaStream_t stream);

/**
 * Op: prepared context K/V into the sequences' caches, for up to eight layers
 *
 * Math: for layer l, projected[l] BF16 [2 Hkv D, W B] holds column j of row b at b W + j: the Hkv
 * key heads, already normed and rotated, then the Hkv value heads. For every j < counts[b], at
 * position p = positions[b W + j], they are written into slot p mod capacity of sequence lanes[b]
 * of caches[l]. Every other slot keeps its values. Exact copies: head_rmsnorm_rope over the key
 * heads and this Op store the bits of context_kv_store.
 * Logical shapes: caches K and V BF16 [D, Hkv, >= capacity, sequences], one geometry for every
 * layer; positions device I32 [W B], consecutive within a row; lanes and counts device I32 [B].
 * Supported domain: D = 128, 1 <= W <= capacity, B >= 1, 0 <= counts[b] <= W.
 * Capturable (positions, lanes and counts read on the device); no workspace.
 */
void glimmer_context_store(const std::array<const Tensor*, 8>& projected,
                           const std::array<DraftKVCacheView, 8>& caches, std::int32_t layers,
                           const Tensor& positions, const Tensor& lanes, const Tensor& counts,
                           cudaStream_t stream);

} // namespace ninfer::ops
