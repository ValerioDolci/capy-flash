#pragma once

#include "ops/common/memory.cuh"
#include "ops/linear/rowsplit/rowsplit_format.cuh"

namespace ninfer::ops::detail {

// The tile of rowsplit_a16_simt_kernel: WarpsPerRow warps split a row at scale-pair boundaries and
// stage GroupsPerWarpStage groups at a time. Predicated keeps the tail tests in every launch.
template <class FormatT, int BlockRows, int BlockTokens, int WarpsPerRow, int GroupsPerWarpStage,
          int Stages, Cache CodeCache, int MinBlocksPerSm, bool Predicated = false>
struct RowSplitA16SimtSchedule {
    using Format = FormatT;
    static_assert(BlockRows > 0 && BlockRows <= 32);
    static_assert(BlockTokens > 0 && BlockTokens <= 8);
    static_assert(WarpsPerRow == 1 || WarpsPerRow == 2 || WarpsPerRow == 4 || WarpsPerRow == 8);
    static_assert(GroupsPerWarpStage > 0 && GroupsPerWarpStage % 2 == 0);
    static_assert(Stages >= 2 && Stages <= 8);
    static_assert(MinBlocksPerSm > 0);
    static constexpr bool kPredicated        = Predicated;
    static constexpr int kBlockRows          = BlockRows;
    static constexpr int kBlockTokens        = BlockTokens;
    static constexpr int kWarpsPerRow        = WarpsPerRow;
    static constexpr int kGroupsPerWarpStage = GroupsPerWarpStage;
    static constexpr int kStages             = Stages;
    static constexpr Cache kCodeCache        = CodeCache;
    static constexpr int kMinBlocksPerSm     = MinBlocksPerSm;
    static constexpr int kWarps              = BlockRows * WarpsPerRow;
    static constexpr int kThreads            = kWarps * 32;
    static constexpr int kStageK             = GroupsPerWarpStage * Format::kGroupK;
    static constexpr int kCodeVecsPerStage   = GroupsPerWarpStage * 2;
    static constexpr int kHighVecsPerStage   = GroupsPerWarpStage * Format::kHighBytesPerGroup / 16;
    static constexpr int kScalePairsPerStage = GroupsPerWarpStage / 2;
    static constexpr int kCodePhases         = (GroupsPerWarpStage + 3) / 4;
    static constexpr int kStagingBytes =
        kWarps * Stages * GroupsPerWarpStage *
        (Format::kCodeBytesPerGroup + Format::kHighBytesPerGroup + Format::kScaleBytesPerGroup);
    static constexpr int kPartialBytes = WarpsPerRow > 1 ? kWarps * BlockTokens * sizeof(float) : 0;
    static constexpr int kSharedBytes =
        ((kStagingBytes > kPartialBytes ? kStagingBytes : kPartialBytes) + 15) / 16 * 16;
    static_assert(kThreads <= 1024);
    static_assert(kSharedBytes <= 48 * 1024, "SIMT shared memory exceeds 48 KiB");
};

} // namespace ninfer::ops::detail
