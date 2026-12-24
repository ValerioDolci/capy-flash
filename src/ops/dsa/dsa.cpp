// ninfer::ops - DeepSeek Sparse Attention wrappers: validate the public contract, then launch.
#include "ninfer/ops/dsa.h"

#include "ops/dsa/launch.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

void require(bool condition, const char* op, const std::string& message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

bool aligned8(const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 8 == 0; }

void require_dense(const Tensor& t, DType dtype, const char* op, const char* label) {
    require(t.dtype == dtype && t.data != nullptr && t.is_contiguous() && t.numel() > 0, op,
            std::string(label) + " must be contiguous and non-empty with the expected dtype");
}

void require_vector(const Tensor& t, DType dtype, std::int64_t elements, const char* op,
                    const char* label) {
    require_dense(t, dtype, op, label);
    require(t.numel() == elements && aligned8(t.data), op,
            std::string(label) + " has the wrong size or is not 8-byte aligned");
}

void require_optional_lanes(const Tensor& t, std::int64_t lanes, const char* op,
                            const char* label) {
    if (t.data == nullptr) { return; }
    require_dense(t, DType::I32, op, label);
    require(t.numel() == lanes, op, std::string(label) + " must be I32 [B]");
}

// A page-major [leading, 64, 1, pages] plane with the view's page count.
void require_plane(const Tensor& t, DType dtype, std::int32_t leading, std::int32_t pages,
                   const char* op, const char* label) {
    require(t.data != nullptr && t.dtype == dtype && t.is_contiguous() && aligned8(t.data) &&
                t.ne[0] == leading && t.ne[1] == kPagedKVPageSize && t.ne[2] == 1 &&
                t.ne[3] == pages,
            op,
            std::string(label) + " must be a contiguous, 8-byte aligned plane [" +
                std::to_string(leading) + ",64,1,pages] of the expected dtype");
}

void require_tables(const DsaKvLayerView& kv, const char* op) {
    require(kv.block_tables.dtype == DType::I32 && kv.block_tables.data != nullptr &&
                kv.block_tables.is_contiguous() && kv.block_tables.ne[0] > 0,
            op, "block tables must be I32 [table_stride, rows]");
}

// The indexer planes (dsa_select).
void require_index_planes(const DsaKvLayerView& kv, const char* op) {
    const std::int32_t pages = kv.index_codes.ne[3];
    require(pages > 0, op, "the layer view has no indexer pages");
    require_plane(kv.index_codes, DType::U8, kDsaIndexDim, pages, op, "indexer codes");
    require_plane(kv.index_scales, DType::FP32, 1, pages, op, "indexer scales");
    require_tables(kv, op);
}

// The K/V planes of the profile (dsa_attention).
void require_kv_planes(const DsaKvLayerView& kv, const char* op) {
    const std::int32_t pages = kv.k_codes.ne[3];
    require(pages > 0, op, "the layer view has no K/V pages");
    if (kv.profile == DsaKvProfile::Fp8E4M3G128) {
        require_plane(kv.k_codes, DType::U8, kDsaHeadDim, pages, op, "K codes");
        require_plane(kv.v_codes, DType::U8, kDsaHeadDim, pages, op, "V codes");
        require_plane(kv.k_scales, DType::FP32, 2, pages, op, "K scales");
        require_plane(kv.v_scales, DType::FP32, 2, pages, op, "V scales");
    } else {
        require(kv.profile == DsaKvProfile::BFloat16, op, "unknown KV profile");
        require_plane(kv.k_codes, DType::BF16, kDsaHeadDim, pages, op, "K values");
        require_plane(kv.v_codes, DType::BF16, kDsaHeadDim, pages, op, "V values");
    }
    require_tables(kv, op);
}

// Every plane (dsa_append).
void require_layer(const DsaKvLayerView& kv, const char* op) {
    require_kv_planes(kv, op);
    require_index_planes(kv, op);
    require(kv.k_codes.ne[3] == kv.index_codes.ne[3], op,
            "K/V and indexer planes must have the same page count");
}

} // namespace

std::vector<KVPlaneGeometry> dsa_kv_planes(DsaKvProfile profile) {
    const auto plane = [](DType dtype, std::int32_t leading) {
        KVPlaneGeometry geometry;
        geometry.dtype          = dtype;
        geometry.leading_extent = leading;
        geometry.head_extent    = 1;
        return geometry;
    };
    if (profile == DsaKvProfile::BFloat16) {
        return {plane(DType::BF16, kDsaHeadDim), plane(DType::BF16, kDsaHeadDim),
                plane(DType::U8, kDsaIndexDim), plane(DType::FP32, 1)};
    }
    return {plane(DType::U8, kDsaHeadDim),  plane(DType::FP32, 2),
            plane(DType::U8, kDsaHeadDim),  plane(DType::FP32, 2),
            plane(DType::U8, kDsaIndexDim), plane(DType::FP32, 1)};
}

void dsa_append(const Tensor& k, const Tensor& v, const Tensor& index_key,
                const Tensor& key_norm_weight, const Tensor& key_norm_bias,
                const Tensor& cache_positions, const Tensor& valid_columns,
                const Tensor& table_rows, const DsaKvLayerView& kv, cudaStream_t stream) {
    constexpr const char* op = "dsa_append";
    require_layer(kv, op);
    require_dense(cache_positions, DType::I32, op, "cache positions");
    require(cache_positions.ne[2] == 1 && cache_positions.ne[3] == 1, op,
            "cache positions must be I32 [W,B]");
    const std::int64_t columns = cache_positions.numel();
    const std::int64_t lanes   = cache_positions.ne[1];
    require(columns <= 0x7FFFFFFF, op, "too many columns");
    require_vector(k, DType::BF16, columns * kDsaHeadDim, op, "k");
    require(k.ne[0] == kDsaHeadDim, op, "k must be BF16 [256,W,B]");
    require_vector(v, DType::BF16, columns * kDsaHeadDim, op, "v");
    require(v.ne[0] == kDsaHeadDim, op, "v must be BF16 [256,W,B]");
    require_vector(index_key, DType::BF16, columns * kDsaIndexDim, op, "index key");
    require(index_key.ne[0] == kDsaIndexDim, op, "index key must be BF16 [128,W,B]");
    require_vector(key_norm_weight, DType::BF16, kDsaIndexDim, op, "key norm weight");
    require_vector(key_norm_bias, DType::BF16, kDsaIndexDim, op, "key norm bias");
    require_dense(table_rows, DType::I32, op, "table rows");
    require(table_rows.numel() == lanes, op, "one table row per lane");
    require_optional_lanes(valid_columns, lanes, op, "valid columns");
    detail::dsa_append_launch(k, v, index_key, key_norm_weight, key_norm_bias, cache_positions,
                              valid_columns, table_rows, kv, stream);
}

std::size_t dsa_select_workspace_bytes(std::uint32_t max_visible_keys, std::int32_t width,
                                       std::int32_t lanes, std::int32_t top_k) {
    constexpr const char* op = "dsa_select_workspace_bytes";
    require(max_visible_keys > 0 && width > 0 && lanes > 0, op, "empty call envelope");
    require(top_k >= 1 && top_k <= kDsaMaxTopK, op, "top_k must be in [1, 2048]");
    // Narrower calls tile differently: size for every width up to `width`. So do shorter ones: the
    // tiles of a pass are what fits its score budget, so a pass of more, shorter rows may need more
    // than one at the whole envelope. Within one tile count the longest rows need the most. From 16
    // columns on the tiles have the same size, and the widest call needs the most.
    std::size_t bytes = 0;
    for (std::int32_t w = 1; w <= width; w = w == 15 ? std::max(width, 16) : w + 1) {
        std::uint32_t keys = max_visible_keys;
        while (keys > 0) {
            const detail::DsaSelectPlan plan = detail::dsa_select_plan(keys, w, lanes, top_k);
            bytes = std::max(bytes, detail::dsa_select_scratch_bytes(plan));
            keys  = detail::dsa_select_longer_pass_keys(plan);
        }
    }
    return bytes + 256;
}

void dsa_select(const Tensor& index_query, const Tensor& head_weights,
                const Tensor& cache_positions, const Tensor& valid_columns,
                const Tensor& table_rows, const DsaKvLayerView& kv, std::int32_t top_k,
                std::uint32_t max_visible_keys, WorkspaceArena& workspace, Tensor& selected,
                Tensor& counts, cudaStream_t stream) {
    constexpr const char* op = "dsa_select";
    require_index_planes(kv, op);
    require(max_visible_keys > 0, op, "the visibility envelope must be positive");
    require(top_k >= 1 && top_k <= kDsaMaxTopK, op, "top_k must be in [1, 2048]");
    require_dense(cache_positions, DType::I32, op, "cache positions");
    require(cache_positions.ne[2] == 1 && cache_positions.ne[3] == 1, op,
            "cache positions must be I32 [W,B]");
    const std::int32_t width   = cache_positions.ne[0];
    const std::int32_t lanes   = cache_positions.ne[1];
    const std::int64_t columns = cache_positions.numel();
    require_vector(index_query, DType::BF16, columns * kDsaIndexHeads * kDsaIndexDim, op,
                   "index query");
    require(index_query.ne[0] == kDsaIndexDim || index_query.ne[0] == kDsaIndexHeads * kDsaIndexDim,
            op, "index query must be BF16 [128,4,W,B]");
    require_dense(head_weights, DType::BF16, op, "head weights");
    require(head_weights.numel() == columns * kDsaIndexHeads &&
                head_weights.ne[0] == kDsaIndexHeads,
            op, "head weights must be BF16 [4,W,B]");
    require_dense(table_rows, DType::I32, op, "table rows");
    require(table_rows.numel() == lanes, op, "one table row per lane");
    require_optional_lanes(valid_columns, lanes, op, "valid columns");
    require_dense(selected, DType::I32, op, "selected");
    require(selected.ne[0] == top_k && selected.numel() == columns * top_k, op,
            "selected must be I32 [top_k,W,B]");
    require_dense(counts, DType::I32, op, "counts");
    require(counts.numel() == columns, op, "counts must be I32 [W,B]");
    const detail::DsaSelectPlan plan =
        detail::dsa_select_plan(max_visible_keys, width, lanes, top_k);
    const std::size_t bytes = detail::dsa_select_scratch_bytes(plan);
    auto scope              = workspace.scope();
    void* scratch           = bytes == 0 ? nullptr : workspace.alloc_bytes(bytes).data;
    detail::dsa_select_launch(index_query, head_weights, cache_positions, valid_columns, table_rows,
                              kv, top_k, plan, scratch, selected, counts, stream);
}

std::size_t dsa_attention_workspace_bytes(std::int32_t query_heads, std::int32_t columns,
                                          std::int32_t top_k) {
    constexpr const char* op = "dsa_attention_workspace_bytes";
    require(query_heads == 16 || query_heads == 8, op, "query heads must be 16 or 8");
    require(columns > 0, op, "columns must be positive");
    require(top_k >= 1 && top_k <= kDsaMaxTopK, op, "top_k must be in [1, 2048]");
    // Narrower calls split further, so size for every width up to `columns`.
    std::size_t bytes = 0;
    for (std::int32_t c = 1; c <= columns; ++c) {
        const std::size_t call = detail::dsa_attention_partial_bytes(c, query_heads, top_k, c);
        if (call == 0) { break; } // wider calls fill the GPU without splitting
        bytes = std::max(bytes, call);
    }
    return bytes + 256;
}

void dsa_attention(const Tensor& q, const Tensor& selected, const Tensor& counts,
                   const Tensor& table_rows, const DsaKvLayerView& kv, float scale,
                   WorkspaceArena& workspace, Tensor& out, cudaStream_t stream,
                   std::int32_t split_columns) {
    constexpr const char* op = "dsa_attention";
    require_kv_planes(kv, op);
    require_dense(q, DType::BF16, op, "q");
    require(q.ne[0] == kDsaHeadDim && (q.ne[1] == 16 || q.ne[1] == 8), op,
            "q must be BF16 [256,16|8,W,B]");
    require(aligned8(q.data), op, "q must be 8-byte aligned");
    require_dense(out, DType::BF16, op, "out");
    require(out.numel() == q.numel() && out.data != q.data && aligned8(out.data), op,
            "out must match q and not alias it");
    require_dense(selected, DType::I32, op, "selected");
    require(selected.ne[0] >= 1 && selected.ne[0] <= kDsaMaxTopK && selected.ne[1] == q.ne[2] &&
                selected.ne[2] == q.ne[3],
            op, "selected must be I32 [top_k,W,B]");
    require_dense(counts, DType::I32, op, "counts");
    require(counts.numel() == static_cast<std::int64_t>(q.ne[2]) * q.ne[3], op,
            "counts must be I32 [W,B]");
    require_dense(table_rows, DType::I32, op, "table rows");
    require(table_rows.numel() == q.ne[3], op, "one table row per lane");
    require(std::isfinite(scale) && scale > 0.0F, op, "scale must be positive and finite");
    const std::int32_t columns = q.ne[2] * q.ne[3];
    require(split_columns == 0 || split_columns >= columns, op,
            "split_columns must be 0 or at least the call's columns");
    const std::int32_t policy = split_columns == 0 ? columns : split_columns;
    const std::size_t bytes   = detail::dsa_attention_partial_bytes(
        columns, q.ne[1], static_cast<std::int32_t>(selected.ne[0]), policy);
    auto scope     = workspace.scope();
    float* partial = bytes == 0 ? nullptr : static_cast<float*>(workspace.alloc_bytes(bytes).data);
    detail::dsa_attention_launch(q, selected, counts, table_rows, kv, scale, partial, out, stream,
                                 policy);
}

} // namespace ninfer::ops
