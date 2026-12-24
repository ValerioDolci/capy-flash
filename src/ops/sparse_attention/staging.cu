// Implements: include/ninfer/ops/sparse_attention.h (QSA K/V staging: qsa_stage_*, qsa_staging_*,
// qsa_count_selected_blocks)
#include "ninfer/ops/sparse_attention.h"
#include "ops/common/kv_staging.cuh"

#include <array>

namespace ninfer::ops {
namespace {

// The heads of the K/V storage, and a selection of whole blocks, then the tail
// (common/kv_staging.cuh).
struct QsaStaging {
    using Kv     = PagedKVBatchLayerView;
    using Region = QsaStagingRegion;

    static constexpr bool kSingleHead       = false;
    static constexpr bool kGroupedSelection = true;

    enum : std::int32_t {
        kHits        = kQsaStagingHits,
        kMisses      = kQsaStagingMisses,
        kShared      = kQsaStagingShared,
        kUncacheable = kQsaStagingUncacheable,
        kCollisions  = kQsaStagingCollisions,
        kPages       = kQsaStagingPages,
        kBlockCalls  = kQsaStagingBlockCalls,
        kPageCalls   = kQsaStagingPageCalls,
        kUnionCalls  = kQsaStagingUnionCalls,
        kUnionStaged = kQsaStagingUnionStaged,
        kStatCount   = kQsaStagingStatCount,
    };

    static constexpr std::array<Tensor Kv::*, 4> planes() {
        return {&Kv::k_pages, &Kv::v_pages, &Kv::k_scale_pages, &Kv::v_scale_pages};
    }

    static std::int32_t heads(const Kv& kv) { return kv.num_kv_heads; }

    static bool same_storage(const Kv& a, const Kv& b) {
        return a.storage == b.storage && a.num_kv_heads == b.num_kv_heads &&
               a.head_dim == b.head_dim;
    }
};

// One thread per selection entry: marks the entry's block (complete blocks only).
__global__ void mark_blocks_kernel(const std::int32_t* selected, const std::int32_t* counts,
                                   const std::int32_t* cache, std::int32_t max_selected,
                                   std::int32_t width, std::uint32_t* bitmap,
                                   std::int32_t bitmap_blocks) {
    const std::int64_t i      = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int32_t column = static_cast<std::int32_t>(i / max_selected);
    const std::int32_t entry  = static_cast<std::int32_t>(i % max_selected);
    if (column >= width || entry >= counts[column]) { return; }
    const std::int32_t block = selected[i] >> 2;
    if (kv_staging::kRatio * block + (kv_staging::kRatio - 1) > cache[column] ||
        block >= bitmap_blocks) {
        return;
    }
    atomicOr(&bitmap[block >> 5], 1U << (block & 31));
}

__global__ void count_blocks_kernel(const std::uint32_t* bitmap, std::int32_t words,
                                    const std::int32_t* cache, std::int32_t width,
                                    long long* stats) {
    __shared__ unsigned long long total;
    if (threadIdx.x == 0) { total = 0; }
    __syncthreads();
    unsigned long long local = 0;
    for (std::int32_t w = static_cast<std::int32_t>(threadIdx.x); w < words; w += blockDim.x) {
        local += static_cast<unsigned long long>(__popc(bitmap[w]));
    }
    atomicAdd(&total, local);
    __syncthreads();
    if (threadIdx.x == 0) {
        std::int32_t last = -1;
        for (std::int32_t c = 0; c < width; ++c) { last = max(last, cache[c]); }
        atomicAdd(reinterpret_cast<unsigned long long*>(&stats[kQsaStagingUnionBlocks]), total);
        atomicAdd(reinterpret_cast<unsigned long long*>(&stats[kQsaStagingVisibleBlocks]),
                  static_cast<unsigned long long>((last + 1) / kv_staging::kRatio));
    }
}

} // namespace

void qsa_stage_visible_pages(const PagedKVBatchLayerView& kv, const Tensor& cache_positions,
                             const Tensor& valid_columns, const Tensor& table_rows,
                             std::uint32_t max_visible_keys, const QsaStagingRegion& region,
                             bool stats, cudaStream_t stream) {
    kv_staging::stage_visible_pages<QsaStaging>("qsa_stage_visible_pages", kv, cache_positions,
                                                valid_columns, table_rows, max_visible_keys, region,
                                                stats, stream);
}

void qsa_stage_selected_blocks(const Tensor& selected, const Tensor& counts,
                               const Tensor& cache_positions, const Tensor& table_rows,
                               const PagedKVBatchLayerView& kv, const QsaStagingRegion& region,
                               std::int32_t layer, bool stats, Tensor& rewritten,
                               cudaStream_t stream) {
    kv_staging::stage_selected_blocks<QsaStaging>("qsa_stage_selected_blocks", selected, counts,
                                                  cache_positions, table_rows, kv, region, layer,
                                                  stats, rewritten, stream);
}

std::size_t qsa_stage_selected_union_workspace_bytes(std::uint32_t max_visible_keys) {
    return kv_staging::selected_union_workspace_bytes("qsa_stage_selected_union_workspace_bytes",
                                                      max_visible_keys);
}

void qsa_stage_selected_union(const Tensor& selected, const Tensor& counts,
                              const Tensor& table_rows, const PagedKVBatchLayerView& kv,
                              std::uint32_t max_visible_keys, const QsaStagingRegion& region,
                              bool stats, WorkspaceArena& workspace, Tensor& rewritten,
                              cudaStream_t stream) {
    kv_staging::stage_selected_union<QsaStaging>("qsa_stage_selected_union", selected, counts,
                                                 table_rows, kv, max_visible_keys, region, stats,
                                                 workspace, rewritten, stream);
}

std::size_t qsa_count_selected_blocks_workspace_bytes(std::uint32_t max_visible_keys) {
    if (max_visible_keys == 0) {
        throw std::invalid_argument("qsa_count_selected_blocks_workspace_bytes: empty envelope");
    }
    const std::size_t blocks =
        (static_cast<std::size_t>(max_visible_keys) + kv_staging::kRatio - 1) / kv_staging::kRatio;
    return (blocks + 31) / 32 * sizeof(std::uint32_t);
}

void qsa_count_selected_blocks(const Tensor& selected, const Tensor& counts,
                               const Tensor& cache_positions, std::uint32_t max_visible_keys,
                               const QsaStagingRegion& region, std::int32_t layer,
                               WorkspaceArena& workspace, cudaStream_t stream) {
    constexpr const char* op = "qsa_count_selected_blocks";
    kv_staging::require_region<QsaStaging>(region, op);
    kv_staging::require(layer >= 0 && layer < region.layers && selected.dtype == DType::I32 &&
                            selected.ne[2] == 1 && counts.numel() == selected.ne[1] &&
                            cache_positions.numel() == selected.ne[1],
                        op, "selected/counts/positions must describe one lane");
    const std::size_t bytes = qsa_count_selected_blocks_workspace_bytes(max_visible_keys);
    const auto blocks       = static_cast<std::int32_t>(bytes * 8);
    const auto words        = static_cast<std::int32_t>(bytes / sizeof(std::uint32_t));
    auto scope              = workspace.scope();
    auto* bitmap            = static_cast<std::uint32_t*>(workspace.alloc_bytes(bytes).data);
    CUDA_CHECK(cudaMemsetAsync(bitmap, 0, bytes, stream));
    const std::int64_t entries = static_cast<std::int64_t>(selected.ne[0]) * selected.ne[1];
    mark_blocks_kernel<<<static_cast<unsigned>((entries + 255) / 256), 256, 0, stream>>>(
        static_cast<const std::int32_t*>(selected.data),
        static_cast<const std::int32_t*>(counts.data),
        static_cast<const std::int32_t*>(cache_positions.data), selected.ne[0], selected.ne[1],
        bitmap, blocks);
    CUDA_CHECK(cudaGetLastError());
    count_blocks_kernel<<<1, 1024, 0, stream>>>(
        bitmap, words, static_cast<const std::int32_t*>(cache_positions.data), selected.ne[1],
        static_cast<long long*>(region.stats.data) +
            static_cast<std::int64_t>(layer) * kQsaStagingStatCount);
    CUDA_CHECK(cudaGetLastError());
}

void qsa_staging_invalidate(const QsaStagingRegion& region, cudaStream_t stream) {
    kv_staging::invalidate<QsaStaging>("qsa_staging_invalidate", region, stream);
}

} // namespace ninfer::ops
