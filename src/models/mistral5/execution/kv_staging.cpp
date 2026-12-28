#include "models/mistral5/execution/kv_staging.h"

#include "core/paged_kv_cache.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::mistral5::execution {

std::size_t staged_dsa_attention_workspace_bytes(bool prefill, std::int32_t columns,
                                                 std::int32_t top_k, std::uint32_t max_visible) {
    const std::int32_t rewritten = prefill ? std::min(columns, kStagingUnionColumns) : columns;
    const std::size_t selection =
        (static_cast<std::size_t>(top_k) * static_cast<std::size_t>(rewritten) * 4U + 255U) / 256U *
        256U;
    return selection +
           (prefill ? ops::dsa_stage_selected_union_workspace_bytes(std::max(max_visible, 1U))
                    : 0U);
}

void staged_dsa_attention(const Tensor& q, const Tensor& selected, const Tensor& counts,
                          const Tensor& positions, const Tensor& valid, const Tensor& table_rows,
                          const ops::DsaKvLayerView& kv, const ops::DsaStagingRegion& region,
                          std::int32_t layer, bool prefill, std::uint32_t max_visible, float scale,
                          WorkspaceArena& work, Tensor& out, cudaStream_t stream) {
    const std::int32_t top_k = selected.ne[0];
    const std::int32_t W     = selected.ne[1];
    const std::int32_t B     = selected.ne[2];
    // Lane b reads its rewritten selection through identity row entry b.
    const Tensor identity = region.table_row.slice(0, 0, B);
    if (!prefill && B == 1 && W > kStagingWindowColumns) {
        for (std::int32_t w0 = 0; w0 < W; w0 += kStagingWindowColumns) {
            const std::int32_t n = std::min(kStagingWindowColumns, W - w0);
            auto scope           = work.scope();
            Tensor rewritten     = work.alloc(DType::I32, {top_k, n, 1});
            const Tensor count   = counts.slice(0, w0, n);
            Tensor range_out     = out.slice(2, w0, n);
            // Every range names the window's first position: only blocks before it are committed
            // (the cache may keep them), and a start that went back would empty the cache.
            ops::dsa_stage_selected_blocks(selected.slice(1, w0, n), count,
                                           positions.slice(0, 0, n), table_rows, kv, region, layer,
                                           false, rewritten, stream);
            // Split the keys as the whole window would: bit-identical columns.
            ops::dsa_attention(q.slice(2, w0, n), rewritten, count, identity, region.pages, scale,
                               work, range_out, stream, W);
        }
        return;
    }
    if (!prefill) {
        auto scope       = work.scope();
        Tensor rewritten = work.alloc(DType::I32, {top_k, W, B});
        ops::dsa_stage_selected_blocks(selected, counts, positions, table_rows, kv, region, layer,
                                       false, rewritten, stream);
        ops::dsa_attention(q, rewritten, counts, identity, region.pages, scale, work, out, stream);
        return;
    }
    if (B != 1) { throw std::logic_error("active KV in RAM prefills one lane at a time"); }
    const std::int64_t visible_pages =
        (static_cast<std::int64_t>(max_visible) + kPagedKVPageSize - 1) / kPagedKVPageSize;
    const std::int64_t visible_blocks = (static_cast<std::int64_t>(max_visible) + 3) / 4;
    if (visible_pages <= region.total_pages() &&
        static_cast<std::int64_t>(W) * top_k >= visible_blocks) {
        ops::dsa_stage_visible_pages(kv, positions, valid, table_rows, max_visible, region, false,
                                     stream);
        ops::dsa_attention(q, selected, counts, identity, region.pages, scale, work, out, stream);
        return;
    }
    const auto step = static_cast<std::int32_t>(std::clamp<std::int64_t>(
        ops::dsa_staging_region_blocks(region) / top_k, 1, kStagingUnionColumns));
    for (std::int32_t w0 = 0; w0 < W; w0 += step) {
        const std::int32_t n = std::min(step, W - w0);
        auto scope           = work.scope();
        Tensor rewritten     = work.alloc(DType::I32, {top_k, n, 1});
        const Tensor range   = selected.slice(1, w0, n);
        const Tensor count   = counts.slice(0, w0, n);
        Tensor range_out     = out.slice(2, w0, n);
        ops::dsa_stage_selected_union(range, count, table_rows, kv, max_visible, region, false,
                                      work, rewritten, stream);
        // Split the keys as the whole chunk would: bit-identical columns.
        ops::dsa_attention(q.slice(2, w0, n), rewritten, count, identity, region.pages, scale, work,
                           range_out, stream, W * B);
    }
}

} // namespace ninfer::models::mistral5::execution
