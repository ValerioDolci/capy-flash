#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

inline constexpr int kGlimmerHeadDim = 128;
// Query heads per KV head in every registered geometry (16/1 and 32/2).
inline constexpr int kGlimmerGroup = 16;
// Keys of one shared-memory tile; a chunk is a whole number of tiles.
inline constexpr int kGlimmerTileKeys = 64;
// Upper bound on the chunks of one query's visible keys.
inline constexpr int kGlimmerMaxChunks = 64;
// Calls with at most this many tokens per row take the split route (per-query bits).
inline constexpr int kGlimmerSplitMaxTokens = 16;

// Canonical decomposition of one query's n visible keys [lo, p]: chunks of glimmer_chunk_keys(n)
// keys from lo, the last one shorter. It depends on n alone, so a query's partials, and with them
// its bits, never depend on the call's T, batch, envelope or block boundaries.
__host__ __device__ constexpr int glimmer_chunk_keys(int visible) {
    constexpr int span = kGlimmerTileKeys * kGlimmerMaxChunks;
    return kGlimmerTileKeys * ((visible + span - 1) / span);
}

__host__ __device__ constexpr int glimmer_chunks(int visible) {
    const int keys = glimmer_chunk_keys(visible);
    return (visible + keys - 1) / keys;
}

// Largest chunk count of a query with at most `visible` keys (the split grid and partials).
__host__ __device__ constexpr int glimmer_chunk_bound(int visible) {
    const int tiles = (visible + kGlimmerTileKeys - 1) / kGlimmerTileKeys;
    return tiles < kGlimmerMaxChunks ? tiles : kGlimmerMaxChunks;
}

struct GlimmerQkPrepOperands {
    const __nv_bfloat16* q_in     = nullptr;
    const __nv_bfloat16* k_in     = nullptr;
    std::int64_t q_column         = 0; // column strides in elements
    std::int64_t k_column         = 0;
    const std::int32_t* positions = nullptr;
    const float* inv_freq         = nullptr; // nullptr: no rotation
    __nv_bfloat16* q_out          = nullptr;
    __nv_bfloat16* k_out          = nullptr;
    float q_scale                 = 1.0f;
    float eps                     = 0.0f;
    std::int32_t query_heads      = 0;
    std::int32_t kv_heads         = 0;
    std::int32_t columns          = 0;
};

void glimmer_qk_prep_launch(const GlimmerQkPrepOperands& operands, cudaStream_t stream);

/** Raw operands of one attention call; strides in elements. */
struct GlimmerAttentionOperands {
    const __nv_bfloat16* q        = nullptr; // contiguous [D, Hq, T, B]
    const __nv_bfloat16* k        = nullptr; // [D, Hkv, T, B]
    const __nv_bfloat16* v        = nullptr;
    const __nv_bfloat16* gate     = nullptr; // nullptr: no output gate
    std::int64_t k_stride[2]      = {};      // column, batch row
    std::int64_t v_stride[2]      = {};
    std::int64_t g_stride[2]      = {};
    const std::int32_t* positions = nullptr;
    const std::int32_t* rows      = nullptr; // ring lane or table row of each batch row
    __nv_bfloat16* out            = nullptr; // contiguous [D, Hq, T, B]
    float* partial_o              = nullptr; // [D, slots, Hq, T*B] (split route)
    float* partial_m              = nullptr; // [slots, Hq, T*B], log2 units
    float* partial_z              = nullptr; // [slots, Hq, T*B]
    std::int32_t* arrivals        = nullptr; // [T*B*Hkv]: one word per (column, KV head)
    std::int32_t slots            = 0;       // chunk slots per (column, head)
    std::int32_t query_heads      = 0;
    std::int32_t kv_heads         = 0;
    std::int32_t tokens           = 0;
    std::int32_t batch            = 0;
    float scale                   = 0.0f;
};

/** Cyclic ring addressing; position x lives at slot x mod capacity. */
struct GlimmerRing {
    __nv_bfloat16* k         = nullptr;
    __nv_bfloat16* v         = nullptr;
    std::int64_t k_stride[3] = {}; // slot, head, lane
    std::int64_t v_stride[3] = {};
    std::int32_t capacity    = 0;
    std::int32_t window      = 0;
    std::int32_t lanes       = 0;
};

/** Page-major paged addressing, 64 positions per page. */
struct GlimmerPages {
    __nv_bfloat16* k                = nullptr;
    __nv_bfloat16* v                = nullptr;
    const std::int32_t* block_table = nullptr;
    std::int64_t k_stride[3]        = {}; // page offset, head, page
    std::int64_t v_stride[3]        = {};
    std::int64_t table_stride[2]    = {}; // logical page, row
    std::int32_t logical_pages      = 0;  // table extents and page count bound guessed addresses
    std::int32_t rows               = 0;
    std::int32_t pages              = 0;
};

// max_visible bounds every query's visible keys (window, or the envelope's maximum).
void glimmer_attention_launch(const GlimmerAttentionOperands& operands, const GlimmerRing& ring,
                              int max_visible, cudaStream_t stream);
void glimmer_attention_launch(const GlimmerAttentionOperands& operands, const GlimmerPages& pages,
                              int max_visible, cudaStream_t stream);

} // namespace ninfer::ops::detail
