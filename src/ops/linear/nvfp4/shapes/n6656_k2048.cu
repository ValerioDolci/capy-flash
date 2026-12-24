#include "ops/linear/nvfp4/nvfp4_column_stable.cuh"

namespace ninfer::ops::detail {
// Hidden 6656: one TP2 rank's attention output (16 query heads of 128 input columns). Up to 16
// columns the sliced-K MMA with 8 K warps at every width (nvfp4_column_stable), so a column has the
// same bits at every width up to 16 (decode, verification, batched lanes, prefill blocks): one
// column with 16-row CTAs (32-row CTAs are 3 % slower there; ninfer_glimmer_head_bench chain on an
// RTX 5070 Ti, 64 calls in a CUDA graph over cold weights, medians of 5), 2..8 columns 32-row CTAs,
// 9..15 the same with 15 staged rows, 16 columns one-stage CTAs (nvfp4_column_stable.cuh). Beyond
// 16, the attention output selection (nvfp4_output). A16 only: uses_a4 is always false.
namespace {
using Geometry = Nvfp4ShapeGeometry<6656, 2048>;
template <int Tokens, int MinBlocksPerSm, int RowTiles, int StageTokens = Tokens>
using Sliced = nvfp4_column_stable::Schedule<8, Tokens, MinBlocksPerSm, RowTiles, StageTokens>;

Nvfp4Launch a16(std::int32_t tokens) {
    if (tokens == 1)
        return nvfp4_linear_a16_sliced_k<Geometry, nvfp4_column_stable::Generic<8, 8, 2>>;
    if (tokens <= 8) return nvfp4_linear_a16_sliced_k<Geometry, Sliced<8, 2, 2>>;
    if (tokens <= 15) return nvfp4_linear_a16_sliced_k<Geometry, Sliced<16, 2, 2, 15>>;
    if (tokens == 16)
        return nvfp4_linear_a16_sliced_k<Geometry, nvfp4_column_stable::OneStage<8, 16, 2, 2>>;
    return nvfp4_output::a16<Geometry>(tokens);
}

bool uses_a4(std::int32_t, std::int32_t) { return false; }
} // namespace

const Nvfp4LinearShape kNvfp4N6656K2048{6656, 2048, a16, nullptr, uses_a4};
} // namespace ninfer::ops::detail
