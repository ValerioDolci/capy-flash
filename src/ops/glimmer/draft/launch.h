#pragma once

// ninfer::ops::detail - private launch prototypes of the wide-block drafter Ops (glimmer_draft.h).

#include <cuda_runtime.h>

#include <cstddef>

namespace ninfer::ops::detail::glimmer_draft {

// Query heads per KV head of the registered geometry.
inline constexpr int kGroup = 4;
// Block columns per CTA (the queries of a column group) and the widest block.
inline constexpr int kGroupColumns = 8;
inline constexpr int kMaxBlock     = 16;
inline constexpr int kMaxRows      = 8;
// Key chunks per KV head: at most kChunks, each at least kMinKeys keys (a 32-key tile per warp).
inline constexpr int kChunks  = 64;
inline constexpr int kMinKeys = 128;

// The context cache of every sequence: K and V [128, kv_heads, slots, sequences], a ring of
// `capacity` (<= slots) positions each.
struct ContextRings {
    const void* k;
    const void* v;
    int capacity;
    int slots;
};

struct ContextStoreLayer {
    const void* projected;
    void* k;
    void* v;
};

struct ContextStoreLayers {
    ContextStoreLayer l[8];
};

// `lanes` null: row 0 is sequence 0.
void sliding_block_attention_launch(const void* qkv, int rows, int query_heads, int kv_heads,
                                    int block, int batch, const ContextRings& rings,
                                    const int* lanes, const int* frontiers, int window, float scale,
                                    float* partial, void* out, cudaStream_t stream);
// A column is `vectors` 16-byte words.
void gather_columns_launch(const void* source, const int* lanes, const int* counts, void* out,
                           int vectors, int width, int batch, std::size_t lane_stride,
                           cudaStream_t stream);
void context_store_launch(const ContextStoreLayers& layers, int count_layers, int kv_heads,
                          int capacity, int slots, int width, int batch, const int* positions,
                          const int* lanes, const int* counts, cudaStream_t stream);

} // namespace ninfer::ops::detail::glimmer_draft
