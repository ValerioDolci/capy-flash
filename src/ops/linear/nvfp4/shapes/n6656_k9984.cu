#include "ops/linear/nvfp4/nvfp4_column_stable.cuh"

namespace ninfer::ops::detail {
// Hidden 6656, FFN 19968: one TP2 rank's down projection (9984 input columns). A16 up to 16
// columns, with the sliced-K MMA of 4 K warps at every width (nvfp4_column_stable), so a column has
// the same bits at every width up to 16 (decode, verification, batched lanes, prefill blocks),
// under AllowA4 and AllowA4Decode too. K = 9984 is not a multiple of the 512-value phase the GEMV,
// SIMT and eight-K-warp schedules need. 32-row CTAs at every width; one column with one staged
// activation row and six CTAs per SM. ninfer_glimmer_head_bench chain on an RTX 5070 Ti (64 calls
// in a CUDA graph over cold weights, medians of 5), against 16-row CTAs at every width: T=1 56.00
// -> 48.26 us, T=16 68.84 -> 54.89 us.
// AllowA4 from 17 columns. One cold quantize + GEMM on the same card (medians of 5 x 9): the 32x64
// MMA tile to 64 columns, the 128x128 two-stage MMA tile to 128 (57 us at 96 against 74 for
// 32x128), then the TMA GEMM, whose 52 row tiles fill the 70 SMs best with 256-column tiles to 256
// (71 us at 192 against 80) and beyond 768, with 128-column tiles between (119 us at 384 against
// 139, 201 at 768 against 213). The weight codes are promoted to L2 in 128-byte lines
// (nvfp4_a4_tma.cu). A16Only beyond 16: the same partition to 32 columns, then the tiled MMA.
namespace {
using Geometry                  = Nvfp4N6656K9984;
constexpr std::int32_t kFirstA4 = 17;
template <int Tokens, int MinBlocksPerSm, int RowTiles>
using Sliced = nvfp4_column_stable::Schedule<4, Tokens, MinBlocksPerSm, RowTiles>;

Nvfp4Launch a16(std::int32_t tokens) {
    if (tokens == 1) return nvfp4_column_stable::one_column<Geometry, 4, 6, 2>;
    if (tokens <= 8) return nvfp4_linear_a16_sliced_k<Geometry, Sliced<8, 2, 2>>;
    if (tokens <= 16) return nvfp4_linear_a16_sliced_k<Geometry, Sliced<16, 2, 2>>;
    if (tokens <= 32) return nvfp4_linear_a16_sliced_k<Geometry, Nvfp4SlicedInstance<32, 4, 2>>;
    if (tokens <= 64)
        return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>>;
    return nvfp4_linear_a16_mma<Geometry, Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>;
}

Nvfp4A4Route a4(std::int32_t tokens) {
    constexpr auto kTma = Nvfp4GeometryId::N6656K9984;
    if (tokens <= 64) return nvfp4_a4_mma_route<Geometry, Nvfp4A4T32R64>();
    if (tokens <= 128) return nvfp4_a4_mma_route<Geometry, Nvfp4A4T128R128Pipelined>();
    if (tokens <= 256) return nvfp4_a4_tma_route<kTma, Nvfp4ScaleLayout::Tiled256>();
    if (tokens <= 768) return nvfp4_a4_tma_route<kTma, Nvfp4ScaleLayout::Tiled128>();
    return nvfp4_a4_tma_route<kTma, Nvfp4ScaleLayout::Tiled256>();
}

bool uses_a4(std::int32_t, std::int32_t max_tokens) { return max_tokens >= kFirstA4; }
} // namespace

const Nvfp4LinearShape kNvfp4N6656K9984{6656, 9984, a16, a4, uses_a4};
} // namespace ninfer::ops::detail
