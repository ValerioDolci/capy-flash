#pragma once

#include "ops/linear/rowsplit/rowsplit_format.cuh"

namespace ninfer::ops::detail {

// How the owner warp of rowsplit_a16_sliced_k_mma_kernel sums the partials of the K warps.
enum class RowSplitSlicedKReduction {
    Linear,
    Pairwise,
};

// The tile of rowsplit_a16_sliced_k_mma_kernel: every warp contracts its own group of 64 weights
// over the whole tile of rows and tokens. A static K specializes a padding-free geometry,
// including physical row strides.
template <class FormatT, int BlockRows, int BlockTokens, int KWarps, int Stages, int MinBlocksPerSm,
          int StaticK = 0, int TokenCapacity = BlockTokens,
          RowSplitSlicedKReduction Reduction = RowSplitSlicedKReduction::Linear>
struct RowSplitA16SlicedKMmaSchedule {
    using Format = FormatT;
    static_assert(BlockRows == 16 || BlockRows == 32);
    static_assert(BlockTokens >= 8 && BlockTokens <= 64 && BlockTokens % 8 == 0);
    static_assert(KWarps == 2 || KWarps == 4 || KWarps == 8);
    static_assert(Stages == 1 || Stages == 2);
    static_assert(MinBlocksPerSm > 0);
    static_assert(StaticK == 0 || (StaticK > 0 && StaticK % 128 == 0));
    static_assert(TokenCapacity > 0 && TokenCapacity <= BlockTokens);

    static constexpr int kBlockRows      = BlockRows;
    static constexpr int kBlockTokens    = BlockTokens;
    static constexpr int kKWarps         = KWarps;
    static constexpr int kStages         = Stages;
    static constexpr int kMinBlocksPerSm = MinBlocksPerSm;
    static constexpr int kStaticK        = StaticK;
    static constexpr int kTokenCapacity  = TokenCapacity;
    static constexpr auto kReduction     = Reduction;

    static constexpr int kThreads   = KWarps * 32;
    static constexpr int kBlockK    = KWarps * Format::kGroupK;
    static constexpr int kMmaRows   = BlockRows / 16;
    static constexpr int kMmaTokens = BlockTokens / 8;

    // Weight planes and BF16 activations. Partial results reuse this storage.
    static constexpr int kStagingBytes =
        Stages * (BlockRows * KWarps *
                      (Format::kCodeBytesPerGroup + Format::kHighBytesPerGroup +
                       Format::kScaleBytesPerGroup) +
                  KWarps * BlockTokens * 64 * 2);
    static constexpr int kPartialBytes = KWarps * BlockRows * BlockTokens * sizeof(float);
    static constexpr int kSharedBytes =
        ((kStagingBytes > kPartialBytes ? kStagingBytes : kPartialBytes) + 15) / 16 * 16;
    static_assert(kSharedBytes <= 48 * 1024, "sliced-K shared memory exceeds 48 KiB");
};

} // namespace ninfer::ops::detail
