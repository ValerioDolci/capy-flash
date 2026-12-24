#pragma once
#include "ops/linear/nvfp4/nvfp4_shape_families.cuh"

// A16 selections up to 16 columns that give a column the same bits at every width: the sliced-K MMA
// at one K-warp count. An output element's reduction depends on the K-warp count only; row tiles,
// staged activation rows, token tile and resident CTAs per SM select speed and not results
// (nvfp4_a16_sliced_k_mma.cuh, nvfp4_schedule.cuh). One column runs an instance of capacity one
// that stages a single activation row, so less shared memory per CTA leaves room for more CTAs.
// Every selection here runs as a programmatic dependent (Nvfp4DependentLaunch): at these widths a
// call is one launch in a chain of short kernels.
//
// An SM holds 100 KiB of shared memory and the driver keeps 1 KiB of it per CTA
// (cudaDeviceProp::reservedSharedMemPerBlock), so two CTAs fit up to 49 KiB each. The token tile of
// 16 over 32 rows takes 50 KiB with 16 staged activation rows, one CTA per SM, and 48 KiB with 15.
// At 16 columns the 32-row tiles stage one K tile at a time instead of two (OneStage, 25 KiB). A
// speculative round of Muse Glimmer on two RTX 5070 Ti (tp 2, perf-max clocks), against 32-row
// tiles with two stages of 16 rows: 18.73 -> 16.69 ms at 9 columns, 19.70 -> 17.66 at 12, 20.87 ->
// 19.63 at 16 with 2049 tokens of context; 20.08 -> 18.04, 21.32 -> 19.28 and 23.12 -> 21.89 with
// 65536. Tiles of 16 rows with two stages also fit two CTAs per SM and take 21.12 ms at 16 columns.
namespace ninfer::ops::detail::nvfp4_column_stable {
template <int KWarps, int Tokens, int MinBlocksPerSm, int RowTiles, int StageTokens = Tokens>
using Schedule = Nvfp4DependentLaunch<
    Nvfp4A16SlicedKMmaSchedule<KWarps, Tokens, MinBlocksPerSm, Cache::ca, Cache::cg,
                               Nvfp4ActivationStage::PaddedZero, 2, RowTiles, StageTokens>>;

// The same with one staged K tile instead of two.
template <int KWarps, int Tokens, int MinBlocksPerSm, int RowTiles>
using OneStage = Nvfp4DependentLaunch<
    Nvfp4A16SlicedKMmaSchedule<KWarps, Tokens, MinBlocksPerSm, Cache::ca, Cache::cg,
                               Nvfp4ActivationStage::PaddedZero, 1, RowTiles>>;

// The generic sliced-K instance (nvfp4_instances.cuh) of a token tile and K-warp count.
template <int Tokens, int KWarps, int Stages>
using Generic = Nvfp4DependentLaunch<Nvfp4SlicedInstance<Tokens, KWarps, Stages>>;

// One column through the token tile of 8 with one staged activation row.
template <class Geometry, int KWarps, int MinBlocksPerSm, int RowTiles>
using OneColumn = Nvfp4ScheduleInstance<
    Nvfp4ShapeSchedule<Geometry, Schedule<KWarps, 8, MinBlocksPerSm, RowTiles, 1>>,
    Geometry::kInputRows, 1, true>;

template <class Geometry, int KWarps, int MinBlocksPerSm, int RowTiles>
void one_column(const Tensor& x, const Weight& w, Tensor& y, cudaStream_t stream) {
    launch_nvfp4_a16_sliced_k_mma<OneColumn<Geometry, KWarps, MinBlocksPerSm, RowTiles>>(
        nvfp4_a16_operands(x, w), LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), w.n},
        LinearIdentityEpilogue{}, stream);
}
} // namespace ninfer::ops::detail::nvfp4_column_stable
