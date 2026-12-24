#include "ops/linear/nvfp4/nvfp4_column_stable.cuh"

namespace ninfer::ops::detail {
// Hidden 6656: the projection of five concatenated hidden states (5 x 6656 input columns) to one.
// Up to 16 columns the sliced-K MMA with 8 K warps at every width (nvfp4_column_stable), so a
// column has the same bits at every width up to 16 (decode, verification, batched lanes, prefill
// blocks): one column with one staged activation row, 32-row CTAs and three CTAs per SM (157.36 us
// against 198.22 with 16-row CTAs; ninfer_glimmer_head_bench chain on an RTX 5070 Ti, 64 calls in a
// CUDA graph over cold weights, medians of 5), 2..8 columns 32-row CTAs, 9..15 the same with 15
// staged rows, 16 columns one-stage CTAs (nvfp4_column_stable.cuh). Beyond 16, the output
// projection selection (nvfp4_output). A16 only: uses_a4 is always false.
namespace {
using Geometry = Nvfp4ShapeGeometry<6656, 33280>;
template <int Tokens, int MinBlocksPerSm, int RowTiles, int StageTokens = Tokens>
using Sliced = nvfp4_column_stable::Schedule<8, Tokens, MinBlocksPerSm, RowTiles, StageTokens>;

Nvfp4Launch a16(std::int32_t tokens) {
    if (tokens == 1) return nvfp4_column_stable::one_column<Geometry, 8, 3, 2>;
    if (tokens <= 8) return nvfp4_linear_a16_sliced_k<Geometry, Sliced<8, 2, 2>>;
    if (tokens <= 15) return nvfp4_linear_a16_sliced_k<Geometry, Sliced<16, 2, 2, 15>>;
    if (tokens == 16)
        return nvfp4_linear_a16_sliced_k<Geometry, nvfp4_column_stable::OneStage<8, 16, 2, 2>>;
    return nvfp4_output::a16<Geometry>(tokens);
}

bool uses_a4(std::int32_t, std::int32_t) { return false; }
} // namespace

const Nvfp4LinearShape kNvfp4N6656K33280{6656, 33280, a16, nullptr, uses_a4};
} // namespace ninfer::ops::detail
