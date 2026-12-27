#pragma once

// ninfer::ops::detail - private launch prototypes for DeepSeek Sparse Attention.

#include "ninfer/ops/dsa.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

void dsa_append_launch(const Tensor& k, const Tensor& v, const Tensor& index_key,
                       const Tensor& key_norm_weight, const Tensor& key_norm_bias,
                       const Tensor& cache_positions, const Tensor& valid_columns,
                       const Tensor& table_rows, const DsaKvLayerView& kv, cudaStream_t stream);

// Selection runs in passes of whole column tiles (up to 16 columns of one lane); a pass scores
// into one FP32 [row_stride, slots] block, slots = pass_tiles * tile_columns.
struct DsaSelectPlan {
    std::int32_t tile_columns;   // 1, 2, 4 or 16
    std::int32_t tiles_per_lane; // ceil(W / tile_columns)
    std::int32_t total_tiles;
    std::int32_t pass_tiles;
    std::int32_t chunk_keys;  // keys per score CTA
    std::int32_t chunks;      // score CTAs per tile
    std::int32_t splits;      // split top-k CTAs per slot
    std::int32_t split_chunk; // keys per split CTA
    std::int64_t row_stride;  // floats per score row
    bool score;               // the envelope exceeds top_k
    bool split;               // long rows use the split top-k
    bool filter;              // long rows use the filtered top-k
};

[[nodiscard]] DsaSelectPlan dsa_select_plan(std::uint32_t max_visible_keys, std::int32_t width,
                                            std::int32_t lanes, std::int32_t top_k);
[[nodiscard]] std::size_t dsa_select_scratch_bytes(const DsaSelectPlan& plan);

// The longest envelope, below the plan's own, whose passes hold more tiles; 0 without one.
[[nodiscard]] std::uint32_t dsa_select_longer_pass_keys(const DsaSelectPlan& plan);

void dsa_select_launch(const Tensor& index_query, const Tensor& head_weights,
                       const Tensor& cache_positions, const Tensor& valid_columns,
                       const Tensor& table_rows, const DsaKvLayerView& kv, std::int32_t top_k,
                       const DsaSelectPlan& plan, void* scratch, Tensor& selected, Tensor& counts,
                       cudaStream_t stream);

struct DsaAttentionSplit {
    std::int32_t splits;     // CTAs per column
    std::int32_t split_keys; // selected keys per split
};

[[nodiscard]] DsaAttentionSplit dsa_attention_split(std::int32_t columns,
                                                    std::int32_t max_selected);
// The partials of `columns` columns split as a call of `split_columns` (>= columns) would.
[[nodiscard]] std::size_t dsa_attention_partial_bytes(std::int32_t columns,
                                                      std::int32_t query_heads,
                                                      std::int32_t max_selected,
                                                      std::int32_t split_columns);
// `partial` holds dsa_attention_partial_bytes; it is unused when the call does not split.
void dsa_attention_launch(const Tensor& q, const Tensor& selected, const Tensor& counts,
                          const Tensor& table_rows, const DsaKvLayerView& kv, float scale,
                          float* partial, Tensor& out, cudaStream_t stream,
                          std::int32_t split_columns);

} // namespace ninfer::ops::detail
