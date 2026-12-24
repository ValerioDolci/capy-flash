#include "ops/linear/nvfp4/nvfp4_column_stable.cuh"

namespace ninfer::ops::detail {
// Hidden 6656: one TP2 rank's q|k|v|gate attention input (2048 + 128 + 128 + 2048 rows). Up to 16
// columns the sliced-K MMA with 8 K warps at every width (nvfp4_column_stable), so a column has the
// same bits at every width up to 16 (decode, verification, batched lanes, prefill blocks): one
// column with one staged activation row and four CTAs per SM (21.70 us against 24.70 with 16-row
// CTAs; ninfer_glimmer_head_bench chain on an RTX 5070 Ti, 64 calls in a CUDA graph over cold
// weights, medians of 5), 2..8 columns 32-row CTAs, 9..15 the same with 15 staged rows, 16 columns
// one-stage CTAs (nvfp4_column_stable.cuh). Beyond 16, the attention q|k|gate|v selection
// (nvfp4_attn_qkgv). A16 only: uses_a4 is always false.
namespace {
using Geometry = Nvfp4ShapeGeometry<4352, 6656>;
template <int Tokens, int MinBlocksPerSm, int RowTiles, int StageTokens = Tokens>
using Sliced = nvfp4_column_stable::Schedule<8, Tokens, MinBlocksPerSm, RowTiles, StageTokens>;

Nvfp4Launch a16(std::int32_t tokens) {
    if (tokens == 1) return nvfp4_column_stable::one_column<Geometry, 8, 4, 1>;
    if (tokens <= 8) return nvfp4_linear_a16_sliced_k<Geometry, Sliced<8, 2, 2>>;
    if (tokens <= 15) return nvfp4_linear_a16_sliced_k<Geometry, Sliced<16, 2, 2, 15>>;
    if (tokens == 16)
        return nvfp4_linear_a16_sliced_k<Geometry, nvfp4_column_stable::OneStage<8, 16, 2, 2>>;
    return nvfp4_attn_qkgv::a16<Geometry>(tokens);
}

bool uses_a4(std::int32_t, std::int32_t) { return false; }
} // namespace

const Nvfp4LinearShape kNvfp4N4352K6656{4352, 6656, a16, nullptr, uses_a4};
} // namespace ninfer::ops::detail
