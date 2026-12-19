#pragma once

// ninfer::ops::detail - private launch prototypes of the wide-block drafter Ops (glimmer_draft.h).

#include <cuda_runtime.h>

namespace ninfer::ops::detail::glimmer_draft {

// Query heads per KV head of the registered geometry.
inline constexpr int kGroup = 4;
// Block columns per CTA (the queries of a column group) and the widest block.
inline constexpr int kGroupColumns = 8;
inline constexpr int kMaxBlock     = 16;
// Key chunks per KV head: at most kChunks, each at least kMinKeys keys (a 32-key tile per warp).
inline constexpr int kChunks  = 64;
inline constexpr int kMinKeys = 128;

void sliding_block_attention_launch(const void* qkv, int rows, int query_heads, int kv_heads,
                                    int block, const void* k_cache, const void* v_cache,
                                    int capacity, const int* frontier, int window, float scale,
                                    float* partial, void* out, cudaStream_t stream);

} // namespace ninfer::ops::detail::glimmer_draft
