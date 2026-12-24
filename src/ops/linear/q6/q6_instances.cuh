#pragma once

#include "ops/linear/rowsplit/rowsplit_mma_schedule.cuh"
#include "ops/linear/rowsplit/rowsplit_simt_schedule.cuh"
#include "ops/linear/rowsplit/rowsplit_sliced_k_schedule.cuh"

namespace ninfer::ops::detail::q6_instances {

using SimtR8T4 = RowSplitA16SimtSchedule<Q6RowSplit, 8, 4, 1, 16, 2, Cache::ca, 1>;

using GemvR4W2G16 = RowSplitA16SimtSchedule<Q6RowSplit, 4, 1, 2, 16, 2, Cache::ca, 1>;
// T = 1 route of the Qwen4Exp draft proposal head (K = 2560 = 40 groups per row, K = 2048 = 32).
using GemvR8W1G8S4Cg   = RowSplitA16SimtSchedule<Q6RowSplit, 8, 1, 1, 8, 4, Cache::cg, 1>;
using SlicedR16T8W4S2  = RowSplitA16SlicedKMmaSchedule<Q6RowSplit, 16, 8, 4, 2, 2>;
using SlicedR32T16W4S2 = RowSplitA16SlicedKMmaSchedule<Q6RowSplit, 32, 16, 4, 2, 2>;
using SlicedR32T32W4S1 = RowSplitA16SlicedKMmaSchedule<Q6RowSplit, 32, 32, 4, 1, 2>;
using SlicedR32T64W2S1 = RowSplitA16SlicedKMmaSchedule<Q6RowSplit, 32, 64, 2, 1, 2>;
using SlicedR16T24W4S2 = RowSplitA16SlicedKMmaSchedule<Q6RowSplit, 16, 24, 4, 2, 2>;
using SlicedR16T32W4S2 = RowSplitA16SlicedKMmaSchedule<Q6RowSplit, 16, 32, 4, 2, 2>;
using SlicedR32T32W4S2 = RowSplitA16SlicedKMmaSchedule<Q6RowSplit, 32, 32, 4, 2, 2>;
using SlicedR32T8W4S2  = RowSplitA16SlicedKMmaSchedule<Q6RowSplit, 32, 8, 4, 2, 2>;

using MmaR64T40K128     = RowSplitA16MmaSchedule<Q6RowSplit, 64, 40, 128, 32, 8, 2, 2, 1>;
using MmaR64T48K128     = RowSplitA16MmaSchedule<Q6RowSplit, 64, 48, 128, 16, 16, 2, 2, 1>;
using MmaR64T56K128     = RowSplitA16MmaSchedule<Q6RowSplit, 64, 56, 128, 32, 8, 2, 2, 1>;
using MmaR64T64K128     = RowSplitA16MmaSchedule<Q6RowSplit, 64, 64, 128, 16, 16, 2, 2, 1>;
using MmaR64T72K128     = RowSplitA16MmaSchedule<Q6RowSplit, 64, 72, 128, 32, 24, 2, 2, 1>;
using MmaR64T80         = RowSplitA16MmaSchedule<Q6RowSplit, 64, 80, 128, 16, 40, 1, 2, 1>;
using MmaR64T96         = RowSplitA16MmaSchedule<Q6RowSplit, 64, 96, 128, 16, 48, 1, 2, 1>;
using MmaR64T112Partial = RowSplitA16MmaSchedule<Q6RowSplit, 64, 112, 64, 64, 16, 2, 1>;
using MmaR64T112        = RowSplitA16MmaSchedule<Q6RowSplit, 64, 112, 64, 16, 112, 2, 1>;
using MmaR64T128        = RowSplitA16MmaSchedule<Q6RowSplit, 64, 128, 64, 64, 32, 2, 1>;

} // namespace ninfer::ops::detail::q6_instances
