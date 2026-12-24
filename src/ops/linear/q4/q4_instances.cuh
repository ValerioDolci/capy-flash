#pragma once
#include "ops/linear/q4/q4_schedule.cuh"
#include "ops/linear/rowsplit/rowsplit_mma_schedule.cuh"
#include "ops/linear/rowsplit/rowsplit_simt_schedule.cuh"
#include "ops/linear/rowsplit/rowsplit_sliced_k_schedule.cuh"

namespace ninfer::ops::detail::q4_instances {
using GemvR4W1 =
    Q4A16GemvSchedule<4, 1, 16, 1, Q4GemvActivationAccess::Direct, Q4GemvLaneMapping::PackedWord8,
                      Q4GemvDecodeMode::Fp16Mantissa, Q4GemvCodeTransfer::AsyncVector16,
                      Q4GemvScaleAccess::SharedPair32, Cache::ca, 0, 1>;
using GemvR1W8K5120 =
    Q4A16GemvSchedule<1, 8, 16, 1, Q4GemvActivationAccess::Direct, Q4GemvLaneMapping::PackedByte2,
                      Q4GemvDecodeMode::ScalarInteger, Q4GemvCodeTransfer::SyncVector16,
                      Q4GemvScaleAccess::Scalar16Shuffle, Cache::ca, 80, 1>;

using MmaR32T64K64Wr16Wt32S2A2B2 = RowSplitA16MmaSchedule<Q4RowSplit, 32, 64, 64, 16, 32, 2, 2>;
using GemvR1W8K6144 =
    Q4A16GemvSchedule<1, 8, 16, 1, Q4GemvActivationAccess::Direct, Q4GemvLaneMapping::PackedByte2,
                      Q4GemvDecodeMode::ScalarInteger, Q4GemvCodeTransfer::SyncVector16,
                      Q4GemvScaleAccess::Scalar16Shuffle, Cache::ca, 6144 / 64, 1>;
using MmaR32T32K64Wr16Wt16S3A3B2 = RowSplitA16MmaSchedule<Q4RowSplit, 32, 32, 64, 16, 16, 3, 2>;
using MmaR32T64K64Wr16Wt32S3A3B2 = RowSplitA16MmaSchedule<Q4RowSplit, 32, 64, 64, 16, 32, 3, 2>;

using MmaR64T64K64Wr32Wt16S2A2B2 = RowSplitA16MmaSchedule<Q4RowSplit, 64, 64, 64, 32, 16, 2, 2>;

using SlicedK5120T16 = RowSplitA16SlicedKMmaSchedule<Q4RowSplit, 16, 16, 8, 1, 6, 5120, 16>;
using SlicedK5120T24 = RowSplitA16SlicedKMmaSchedule<Q4RowSplit, 16, 24, 8, 1, 6, 5120, 24>;

using SlicedK5120T4 = RowSplitA16SlicedKMmaSchedule<Q4RowSplit, 16, 8, 8, 1, 6, 5120, 4>;

using MmaR64T48K64Wr16Wt16S2A2B2 = RowSplitA16MmaSchedule<Q4RowSplit, 64, 48, 64, 16, 16, 2, 2>;

using MmaR64T80K64Wr16Wt40S2A2B1   = RowSplitA16MmaSchedule<Q4RowSplit, 64, 80, 64, 16, 40, 2, 1>;
using MmaR64T96K64Wr32Wt16S2A2B1   = RowSplitA16MmaSchedule<Q4RowSplit, 64, 96, 64, 32, 16, 2, 1>;
using MmaR64T112K64Wr32Wt16S2A2B1  = RowSplitA16MmaSchedule<Q4RowSplit, 64, 112, 64, 32, 16, 2, 1>;
using MmaR64T112K64Wr16Wt112S2A2B1 = RowSplitA16MmaSchedule<Q4RowSplit, 64, 112, 64, 16, 112, 2, 1>;
using MmaR64T120K64Wr32Wt24S2A2B1  = RowSplitA16MmaSchedule<Q4RowSplit, 64, 120, 64, 32, 24, 2, 1>;
using MmaR64T120K64Wr16Wt120S2A2B1 = RowSplitA16MmaSchedule<Q4RowSplit, 64, 120, 64, 16, 120, 2, 1>;
using MmaR64T128K64Wr64Wt32S2A2B1  = RowSplitA16MmaSchedule<Q4RowSplit, 64, 128, 64, 64, 32, 2, 1>;

using SlicedR16T8W4S2      = RowSplitA16SlicedKMmaSchedule<Q4RowSplit, 16, 8, 4, 2, 2>;
using SlicedR16T8Capacity4 = RowSplitA16SlicedKMmaSchedule<Q4RowSplit, 16, 8, 4, 2, 2, 0, 4>;
using SlicedR16T16W4S2     = RowSplitA16SlicedKMmaSchedule<Q4RowSplit, 16, 16, 4, 2, 2>;
using SlicedR16T16W2S2     = RowSplitA16SlicedKMmaSchedule<Q4RowSplit, 16, 16, 2, 2, 2>;
using SlicedR16T32W4S2     = RowSplitA16SlicedKMmaSchedule<Q4RowSplit, 16, 32, 4, 2, 2>;
using SlicedR32T8W4S2      = RowSplitA16SlicedKMmaSchedule<Q4RowSplit, 32, 8, 4, 2, 2>;
using SlicedR32T16W4S2     = RowSplitA16SlicedKMmaSchedule<Q4RowSplit, 32, 16, 4, 2, 2>;
using SlicedR32T16W4S1     = RowSplitA16SlicedKMmaSchedule<Q4RowSplit, 32, 16, 4, 1, 2>;
using SlicedR32T32W4S1     = RowSplitA16SlicedKMmaSchedule<Q4RowSplit, 32, 32, 4, 1, 2>;
using SlicedR32T32W4S2     = RowSplitA16SlicedKMmaSchedule<Q4RowSplit, 32, 32, 4, 2, 2>;
using SlicedR32T32W2S2     = RowSplitA16SlicedKMmaSchedule<Q4RowSplit, 32, 32, 2, 2, 2>;
using MmaR32T32K128S2A2    = RowSplitA16MmaSchedule<Q4RowSplit, 32, 32, 128, 16, 16, 2, 2, 2>;
using MmaR64T64K128S2A1    = RowSplitA16MmaSchedule<Q4RowSplit, 64, 64, 128, 16, 32, 2, 2, 1>;
using MmaR32T128K64S2A2    = RowSplitA16MmaSchedule<Q4RowSplit, 32, 128, 64, 32, 32, 2, 2, 2>;
using SimtR4T4W2G8S2       = RowSplitA16SimtSchedule<Q4RowSplit, 4, 4, 2, 8, 2, Cache::ca, 1>;
} // namespace ninfer::ops::detail::q4_instances
