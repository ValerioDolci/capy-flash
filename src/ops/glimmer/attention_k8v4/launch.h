#pragma once

#include "ops/glimmer/attention/launch.h"

#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {

/**
 * Pages of K in INT8 and V in NVFP4: per position and KV head 128 bytes of K, each a code plus 128,
 * with 2 FP16 scales, one per 64 values, and 64 bytes of E2M1 codes of V with 8 E4M3 scales, one
 * per 16; planes [row, 64, Hkv, pages], contiguous. The codes of a row are ordered for the operands
 * of a 16x8x16 product, so that a lane finds its values side by side:
 *   K  word 8 j + u, byte p:   value 16 u + 8 (p % 2) + 2 j + p / 2
 *   V  word 2 n + u, nibble i: value 8 (8 u + i) + n
 * Scales are in the order of the values.
 */
inline constexpr int kGlimmerK8v4KeyBytes    = kGlimmerHeadDim;
inline constexpr int kGlimmerK8v4KeyScales   = kGlimmerHeadDim / 64;
inline constexpr int kGlimmerK8v4ValueBytes  = kGlimmerHeadDim / 2;
inline constexpr int kGlimmerK8v4ValueScales = kGlimmerHeadDim / 16;

__host__ __device__ constexpr int glimmer_k8v4_key_value(int word, int byte) {
    return 16 * (word % 8) + 8 * (byte % 2) + 2 * (word / 8) + byte / 2;
}

__host__ __device__ constexpr int glimmer_k8v4_value_value(int word, int nibble) {
    return 8 * (8 * (word % 2) + nibble) + word / 2;
}

// Keys an attention block takes in one step, two pages, and the columns of a row it holds.
inline constexpr int kGlimmerK8v4Batch   = 128;
inline constexpr int kGlimmerK8v4Columns = 8;
// Attention blocks a call aims at: one for each SM of an RTX 5070 Ti (an SM holds one).
inline constexpr int kGlimmerK8v4Blocks = 70;

// Most chunks a query's visible keys are divided into, by the tokens per row of the call or of the
// longer one it is a part of: the same up to 16, then as many as give the target of blocks. Never
// more for more tokens.
constexpr int glimmer_k8v4_max_chunks(int tokens) {
    if (tokens <= kGlimmerSplitMaxTokens) return kGlimmerK8v4Blocks;
    const int groups = (tokens + kGlimmerK8v4Columns - 1) / kGlimmerK8v4Columns;
    return groups < kGlimmerK8v4Blocks ? kGlimmerK8v4Blocks / groups : 1;
}

// Decomposition of a query's n visible keys [0, p]: chunks of glimmer_k8v4_chunk_keys keys, whole
// batches, the last one shorter. It depends on n and max_chunks alone, and the sums of a batch on
// its keys alone, so with the same max_chunks a query's bits never depend on the call's T, batch,
// envelope or block boundaries.
__host__ __device__ constexpr int glimmer_k8v4_chunk_keys(int visible, int max_chunks) {
    const int span = kGlimmerK8v4Batch * max_chunks;
    return kGlimmerK8v4Batch * ((visible + span - 1) / span);
}

__host__ __device__ constexpr int glimmer_k8v4_chunks(int visible, int max_chunks) {
    const int keys = glimmer_k8v4_chunk_keys(visible, max_chunks);
    return (visible + keys - 1) / keys;
}

// Largest chunk count of a query with at most `visible` keys (the split grid and partials).
__host__ __device__ constexpr int glimmer_k8v4_chunk_bound(int visible, int max_chunks) {
    const int batches = (visible + kGlimmerK8v4Batch - 1) / kGlimmerK8v4Batch;
    return batches < max_chunks ? batches : max_chunks;
}

struct GlimmerK8v4Pages {
    std::uint8_t* k_codes           = nullptr;
    __half* k_scales                = nullptr;
    std::uint8_t* v_codes           = nullptr;
    std::uint8_t* v_scales          = nullptr;
    const std::int32_t* block_table = nullptr;
    std::int64_t table_stride       = 0; // of a table row, in entries
};

// Appends the call's rows, then attends over the pages alone, a query's keys in up to max_chunks
// chunks. operands.slots bounds every query's chunks; operands.arrivals is unused.
void glimmer_attention_k8v4_launch(const GlimmerAttentionOperands& operands,
                                   const GlimmerK8v4Pages& pages, int max_chunks,
                                   cudaStream_t stream);

} // namespace ninfer::ops::detail
