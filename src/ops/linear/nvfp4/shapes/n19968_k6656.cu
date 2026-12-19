#include "ops/linear/nvfp4/nvfp4_gate_up_6656.cuh"

namespace ninfer::ops::detail {
// Hidden 6656, FFN 19968: one TP2 rank's gate|up (9984 + 9984 rows). A16 up to 16 columns, with the
// sliced-K MMA of 8 K warps at every width (nvfp4_column_stable), so a column has the same bits at
// every width up to 16 (decode, verification, batched lanes, prefill blocks), under AllowA4 and
// AllowA4Decode too: one column with 16-row CTAs, 2..16 columns 32-row CTAs (nvfp4_gate_up_6656,
// shared with linear_swiglu).
// ninfer_glimmer_head_bench chain on an RTX 5070 Ti (64 calls in a CUDA graph over cold weights,
// medians of 5), against 16-row CTAs at every width: T=16 135.39 -> 109.48 us, T=1 90.77 us.
// AllowA4 from 17 columns. One cold quantize + GEMM on the same card (medians of 5 x 9): the 32x64
// MMA tile to 32 columns (94 us against 106 for 32x128), the 64x128 tile to 64, then the TMA GEMM
// with 128-column tiles to 640 (111 us at 96 columns against 119 for the 128x128 MMA, 182 at 384
// against 227 for 256-column tiles) and with 256-column tiles beyond (326 against 358 at 768). The
// weight codes are promoted to L2 in 128-byte lines (nvfp4_a4_tma.cu). A16Only beyond 16: the
// gate|up family's A16 selection.
namespace {
using Geometry                  = Nvfp4N19968K6656;
constexpr std::int32_t kFirstA4 = 17;

Nvfp4Launch a16(std::int32_t tokens) {
    if (tokens <= nvfp4_gate_up_6656::kColumnStableTokens) {
        return nvfp4_gate_up_6656::with_schedule(tokens, []<class Schedule>() -> Nvfp4Launch {
            return nvfp4_linear_a16_sliced_k<Geometry, Schedule>;
        });
    }
    return nvfp4_gate_up::a16<Geometry>(tokens);
}

Nvfp4A4Route a4(std::int32_t tokens) {
    constexpr auto kTma = Nvfp4GeometryId::N19968K6656;
    if (tokens <= 32) return nvfp4_a4_mma_route<Geometry, Nvfp4A4T32R64>();
    if (tokens <= 64) return nvfp4_a4_mma_route<Geometry, Nvfp4A4T64R128>();
    if (tokens <= 640) return nvfp4_a4_tma_route<kTma, Nvfp4ScaleLayout::Tiled128>();
    return nvfp4_a4_tma_route<kTma, Nvfp4ScaleLayout::Tiled256>();
}

bool uses_a4(std::int32_t, std::int32_t max_tokens) { return max_tokens >= kFirstA4; }
} // namespace

const Nvfp4LinearShape kNvfp4N19968K6656{19968, 6656, a16, a4, uses_a4};
} // namespace ninfer::ops::detail
