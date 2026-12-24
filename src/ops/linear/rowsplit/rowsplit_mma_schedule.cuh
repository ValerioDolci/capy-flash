#pragma once

#include "ops/common/memory.cuh"
#include "ops/linear/rowsplit/rowsplit_format.cuh"

namespace ninfer::ops::detail {

// The tile of rowsplit_a16_mma_kernel. Weights are staged in pairs of scales; activations follow
// the weight stages or, with ActivationStages = 1, share one buffer.
template <class FormatT, int BlockRows, int BlockTokens, int BlockK, int WarpRows, int WarpTokens,
          int Stages, int MinBlocksPerSm, int ActivationStages = Stages>
struct RowSplitA16MmaSchedule {
    using Format                      = FormatT;
    static constexpr int kBlockRows   = BlockRows;
    static constexpr int kBlockTokens = BlockTokens;
    static constexpr int kBlockK      = BlockK;
    static constexpr int kWarpRows    = WarpRows;
    static constexpr int kWarpTokens  = WarpTokens;

    static constexpr int kStages           = Stages;
    static constexpr int kActivationStages = ActivationStages;
    static constexpr int kMinBlocksPerSm   = MinBlocksPerSm;

    static constexpr int kWarpGridRows   = kBlockRows / kWarpRows;
    static constexpr int kWarpGridTokens = kBlockTokens / kWarpTokens;
    static constexpr int kWarps          = kWarpGridRows * kWarpGridTokens;
    static constexpr int kThreads        = kWarps * 32;
    static constexpr int kMmaRows        = kWarpRows / 16;
    static constexpr int kMmaTokens      = kWarpTokens / 8;
    static constexpr int kMmaKSteps      = kBlockK / 16;
    static constexpr int kGroupsPerK     = kBlockK / Format::kGroupK;
    static constexpr int kScaleBytes     = 2 * Format::kScaleBytesPerGroup;

    static constexpr int kSharedBytes =
        kBlockRows * kBlockK * static_cast<int>(sizeof(__nv_bfloat16)) +
        kActivationStages * kBlockTokens * kBlockK * static_cast<int>(sizeof(__nv_bfloat16)) +
        kStages * kBlockRows * kGroupsPerK *
            (Format::kCodeBytesPerGroup + Format::kHighBytesPerGroup + kScaleBytes);

    static_assert(kBlockRows > 0 && kBlockTokens > 0 && kBlockK > 0);
    static_assert(kBlockK % Format::kGroupK == 0, "a K tile must contain complete quant groups");
    static_assert(kBlockRows % kWarpRows == 0 && kBlockTokens % kWarpTokens == 0,
                  "a block tile must divide into warp tiles");
    static_assert(kWarpRows % 16 == 0 && kWarpTokens % 8 == 0,
                  "a warp tile must be composed of m16n8 MMA tiles");
    static_assert(kStages >= 1 && kStages <= 8, "the cp.async pipeline depth must fit cp_wait");
    static_assert(kActivationStages == 1 || kActivationStages == kStages,
                  "activation staging is single-buffered or follows the weight pipeline");
    static_assert(kActivationStages == kStages || kStages < 8,
                  "single-buffered activations need a separate async group");
    static_assert(kMinBlocksPerSm >= 1);
    static_assert(kWarps >= 1 && kThreads <= 1024);
    static_assert(kSharedBytes <= 48 * 1024, "staged shared memory exceeds the static 48 KiB");
};

} // namespace ninfer::ops::detail
