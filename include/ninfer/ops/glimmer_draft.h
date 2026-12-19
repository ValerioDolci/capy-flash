#pragma once

// Ops of a block drafter whose block is wider than the DSpark drafter's (dspark_draft.h, at most 8
// columns): the non-causal attention of a block of up to 16 columns over a sliding window of a
// context cache.

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/dspark_draft.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * Op: non-causal block attention over a sliding context window, blocks of up to 16 columns
 *
 * Math: qkv BF16 [rows, B] holds per column the query heads [0, Hq D), the block keys
 * [Hq D, (Hq + Hkv) D) and values [(Hq + Hkv) D, (Hq + 2 Hkv) D) (already normed and rotated).
 * With P = *frontier, the query of block column t (position P + t) sees the cached positions p
 * with P + t - p < window, i.e. [max(0, P + t - window + 1), P), read from slot p mod capacity of
 * the cache, and all B block keys:
 *   out[:, h, t] = bf16(sum_j softmax_j(scale * f32(q_{h,t}) . f32(k_j)) f32(v_j)), head h reading
 *   KV head h / (Hq / Hkv). FP32 scores and softmax.
 * Logical shapes: cache K and V BF16 [D, Hkv, >= capacity]; frontier I32 [1] on the device; out
 * BF16 [Hq D, B] contiguous, overlapping no input.
 * Supported domain: D = 128, 1 <= B <= 16, Hq = 4 Hkv, window >= 2, capacity >= window (no live
 * slot reused).
 * Workspace: glimmer_sliding_block_attention_workspace_bytes(Hq, B).
 * Execution: stream ordered, capturable (P read on the device).
 */
void glimmer_sliding_block_attention(const Tensor& qkv, std::int32_t query_heads,
                                     std::int32_t kv_heads, const DraftKVCacheView& cache,
                                     const Tensor& frontier, std::int32_t window, float scale,
                                     WorkspaceArena& workspace, Tensor& out, cudaStream_t stream);
[[nodiscard]] std::size_t glimmer_sliding_block_attention_workspace_bytes(std::int32_t query_heads,
                                                                          std::int32_t block);

} // namespace ninfer::ops
