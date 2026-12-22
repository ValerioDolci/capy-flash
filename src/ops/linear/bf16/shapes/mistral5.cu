#include "ops/linear/bf16/bf16_launch.cuh"
#include "ops/linear/bf16/bf16_shapes.h"

namespace ninfer::ops::detail {
// Mistral 5 Nano projections kept in BF16 by the release, at prefill widths: the GDP input parent
// q|k|v|gate|decay|beta [18528|9264, 3072] (tp 1 | tp 2 heads), the GDP output [3072, 1536|768],
// the latent MoE down [768, 3072] and up [3072, 768], the indexer key|weights [132, 3072].
// Decode and verification widths (T <= 16, the generic GEMV) keep the generic route. Beyond, the
// TMA tensor-core kernel: per output element FP32 accumulators from 0, one BF16 x BF16 m16n8k16
// product per 16 values of K in increasing K, one BF16 rounding, as the generic tiled kernel, hence
// the generic route's bits. The GDP input parent takes 128 x 128 tiles rastered in groups of 16 row
// tiles from T = 513 (its weight, 57 MB at tp 2, does not stay in L2 across token tiles), 64 x 128
// row-fast tiles below; the indexer's 132 rows 48-row tiles (3 of them instead of 3 x 64); the
// other shapes the 64 x 128 row-fast tiles of the Qwen3.8 dense family. Schedules and cutoffs:
// cold-L2 sweep of 11 schedules on RTX 5070 Ti at perf-max clocks, T 17..16384.
namespace {
using TmaR48T128K64S2 = Bf16A16TmaMmaSchedule<48, 128, 64, 48, 32, 2, 1, Bf16MmaRaster::RowFast>;
using TmaR64T128K64S2 = Bf16A16TmaMmaSchedule<64, 128, 64, 32, 32, 2, 1, Bf16MmaRaster::RowFast>;
using TmaR128T128K64S2 =
    Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 2, 1, Bf16MmaRaster::Grouped, 16>;
constexpr std::int32_t kGenericMaxTokens  = 16;
constexpr std::int32_t kWideTileMinTokens = 513;
} // namespace

template <int Rows, int K>
Bf16Launch select_bf16_mistral5(std::int32_t tokens) {
    if (tokens <= kGenericMaxTokens) return launch_bf16_generic;
    if constexpr (Rows == 132) return launch_bf16_tma_mma<TmaR48T128K64S2>;
    if constexpr (Rows >= 9264) {
        if (tokens >= kWideTileMinTokens) return launch_bf16_tma_mma<TmaR128T128K64S2>;
    }
    return launch_bf16_tma_mma<TmaR64T128K64S2>;
}

template Bf16Launch select_bf16_mistral5<18528, 3072>(std::int32_t);
template Bf16Launch select_bf16_mistral5<9264, 3072>(std::int32_t);
template Bf16Launch select_bf16_mistral5<3072, 1536>(std::int32_t);
template Bf16Launch select_bf16_mistral5<3072, 768>(std::int32_t);
template Bf16Launch select_bf16_mistral5<768, 3072>(std::int32_t);
template Bf16Launch select_bf16_mistral5<132, 3072>(std::int32_t);

// The Pixtral vision tower: q|k|v [6144, 2048], the attention output [2048, 2048], gate|up
// [12288, 2048], down [2048, 6144], the patch merger [2048, 8192] and the adapter [3072, 2048],
// [3072, 3072], at an image's patch widths (hundreds to ~13,600 columns; the MLP in passes of
// 1,024). They took the generic tiled GEMM, 80 % of an encode; the TMA kernel computes the
// same bits (see above). 128 x 128 grouped tiles from T = 513, 64 x 128 row-fast below.
template <int Rows, int K>
Bf16Launch select_bf16_mistral5_vision(std::int32_t tokens) {
    if (tokens <= kGenericMaxTokens) return launch_bf16_generic;
    if (tokens >= kWideTileMinTokens) return launch_bf16_tma_mma<TmaR128T128K64S2>;
    return launch_bf16_tma_mma<TmaR64T128K64S2>;
}

template Bf16Launch select_bf16_mistral5_vision<6144, 2048>(std::int32_t);
template Bf16Launch select_bf16_mistral5_vision<2048, 2048>(std::int32_t);
template Bf16Launch select_bf16_mistral5_vision<12288, 2048>(std::int32_t);
template Bf16Launch select_bf16_mistral5_vision<2048, 6144>(std::int32_t);
template Bf16Launch select_bf16_mistral5_vision<2048, 8192>(std::int32_t);
template Bf16Launch select_bf16_mistral5_vision<3072, 2048>(std::int32_t);
template Bf16Launch select_bf16_mistral5_vision<3072, 3072>(std::int32_t);
} // namespace ninfer::ops::detail
