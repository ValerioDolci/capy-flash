#include "ops/linear/nvfp4/nvfp4_shape_families.cuh"

namespace ninfer::ops::detail {
// Hidden 6656: one TP2 rank's 512 + 512 key|value parent. Up to 16 columns the sliced-K MMA with 8
// K warps at every width: its per-column reduction depends on the K-warp count only
// (nvfp4_a16_sliced_k_mma.cuh), so a column has the same bits at every width up to 16 (decode,
// verification, batched lanes, prefill blocks); beyond, the attention q|k|gate|v selection
// (nvfp4_attn_qkgv). A16 only: uses_a4 is always false.
namespace {
using Geometry = Nvfp4ShapeGeometry<1024, 6656>;

Nvfp4Launch a16(std::int32_t tokens) {
    if (tokens <= 8) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<8, 8, 2>>;
    if (tokens <= 16) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<16, 8, 2>>;
    return nvfp4_attn_qkgv::a16<Geometry>(tokens);
}

bool uses_a4(std::int32_t, std::int32_t) { return false; }
} // namespace

const Nvfp4LinearShape kNvfp4N1024K6656{1024, 6656, a16, nullptr, uses_a4};
} // namespace ninfer::ops::detail
