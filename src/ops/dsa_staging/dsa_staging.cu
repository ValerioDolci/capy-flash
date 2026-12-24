// Implements: include/ninfer/ops/dsa_staging.h (DSA K/V staging: dsa_stage_*, dsa_staging_*)
#include "ninfer/ops/dsa_staging.h"
#include "ops/common/kv_staging.cuh"

#include <array>

namespace ninfer::ops {
namespace {

// One K/V head, and a selection of single positions in ascending order (common/kv_staging.cuh).
struct DsaStaging {
    using Kv     = DsaKvLayerView;
    using Region = DsaStagingRegion;

    static constexpr bool kSingleHead       = true;
    static constexpr bool kGroupedSelection = false;

    enum : std::int32_t {
        kHits        = kDsaStagingHits,
        kMisses      = kDsaStagingMisses,
        kShared      = kDsaStagingShared,
        kUncacheable = kDsaStagingUncacheable,
        kCollisions  = kDsaStagingCollisions,
        kPages       = kDsaStagingPages,
        kBlockCalls  = kDsaStagingBlockCalls,
        kPageCalls   = kDsaStagingPageCalls,
        kUnionCalls  = kDsaStagingUnionCalls,
        kUnionStaged = kDsaStagingUnionStaged,
        kStatCount   = kDsaStagingStatCount,
    };

    static constexpr std::array<Tensor Kv::*, 4> planes() {
        return {&Kv::k_codes, &Kv::k_scales, &Kv::v_codes, &Kv::v_scales};
    }

    static std::int32_t heads(const Kv&) { return 1; }

    static bool same_storage(const Kv& a, const Kv& b) { return a.profile == b.profile; }
};

} // namespace

void dsa_stage_visible_pages(const DsaKvLayerView& kv, const Tensor& cache_positions,
                             const Tensor& valid_columns, const Tensor& table_rows,
                             std::uint32_t max_visible_keys, const DsaStagingRegion& region,
                             bool stats, cudaStream_t stream) {
    kv_staging::stage_visible_pages<DsaStaging>("dsa_stage_visible_pages", kv, cache_positions,
                                                valid_columns, table_rows, max_visible_keys, region,
                                                stats, stream);
}

void dsa_stage_selected_blocks(const Tensor& selected, const Tensor& counts,
                               const Tensor& cache_positions, const Tensor& table_rows,
                               const DsaKvLayerView& kv, const DsaStagingRegion& region,
                               std::int32_t layer, bool stats, Tensor& rewritten,
                               cudaStream_t stream) {
    kv_staging::stage_selected_blocks<DsaStaging>("dsa_stage_selected_blocks", selected, counts,
                                                  cache_positions, table_rows, kv, region, layer,
                                                  stats, rewritten, stream);
}

std::size_t dsa_stage_selected_union_workspace_bytes(std::uint32_t max_visible_keys) {
    return kv_staging::selected_union_workspace_bytes("dsa_stage_selected_union_workspace_bytes",
                                                      max_visible_keys);
}

void dsa_stage_selected_union(const Tensor& selected, const Tensor& counts,
                              const Tensor& table_rows, const DsaKvLayerView& kv,
                              std::uint32_t max_visible_keys, const DsaStagingRegion& region,
                              bool stats, WorkspaceArena& workspace, Tensor& rewritten,
                              cudaStream_t stream) {
    kv_staging::stage_selected_union<DsaStaging>("dsa_stage_selected_union", selected, counts,
                                                 table_rows, kv, max_visible_keys, region, stats,
                                                 workspace, rewritten, stream);
}

void dsa_staging_invalidate(const DsaStagingRegion& region, cudaStream_t stream) {
    kv_staging::invalidate<DsaStaging>("dsa_staging_invalidate", region, stream);
}

} // namespace ninfer::ops
