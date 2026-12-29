#include "ops/linear/bf16/bf16_launch.cuh"
#include "ops/linear/bf16/bf16_shapes.h"

namespace ninfer::ops::detail {
// Muse Glimmer's image tower, projections with a fused bias at an image's patch widths (hundreds to
// 16,384 columns; the MLP in passes of 1,024): q|k|v [4608, 1536], the attention output
// [1536, 1536], fc1 [8960, 1536] and fc2 [1536, 8960]. The TMA tensor-core kernel accumulates each
// output element as the generic tiled kernel (see mistral5.cu) and adds bias[row] to the FP32
// result before its one BF16 rounding, as bf16_generic_bias.cu, hence the generic route's bits.
// 128 x 128 grouped tiles from T = 513, 64 x 128 row-fast below: the Pixtral tower's schedules.
namespace {
using TmaR64T128K64S2 = Bf16A16TmaMmaSchedule<64, 128, 64, 32, 32, 2, 1, Bf16MmaRaster::RowFast>;
using TmaR128T128K64S2 =
    Bf16A16TmaMmaSchedule<128, 128, 64, 64, 32, 2, 1, Bf16MmaRaster::Grouped, 16>;
constexpr std::int32_t kGenericMaxTokens  = 16;
constexpr std::int32_t kWideTileMinTokens = 513;

struct BiasEpilogue {
    const __nv_bfloat16* bias;

    __device__ __forceinline__ float apply(int row, int, float value) const {
        return value + __bfloat162float(bias[row]);
    }
};

template <class Schedule>
void launch_tma_bias(const Tensor& x, const Weight& w, const Tensor& bias, Tensor& out,
                     cudaStream_t stream) {
    launch_bf16_a16_tma_mma<Schedule>(
        bf16_a16_operands(x, w), LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
        BiasEpilogue{static_cast<const __nv_bfloat16*>(bias.data)}, stream);
}
} // namespace

Bf16BiasLaunch select_bf16_glimmer_vision_bias(std::int32_t tokens) {
    if (tokens <= kGenericMaxTokens) return launch_bf16_generic_bias;
    if (tokens >= kWideTileMinTokens) return launch_tma_bias<TmaR128T128K64S2>;
    return launch_tma_bias<TmaR64T128K64S2>;
}

// The coefficients of the drafter's convolutions, [1664, 6656] at the width of its blocks: tensor
// cores over slices of K, tiles of 16 rows and every column of the call, so that a weight is read
// once (the generic route reads it once per 8 columns). A column has the same bits at every width
// up to 16, which are not the generic route's.
template <int Tokens>
using DraftConv =
    Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, Tokens, 8, 64, 2, Cache::cg, Cache::cg, 2>,
                         6656>;

Bf16Launch select_bf16_glimmer_draft_conv(std::int32_t tokens) {
    if (tokens <= 8) return launch_bf16_sliced_k_mma<DraftConv<8>>;
    if (tokens <= 16) return launch_bf16_sliced_k_mma<DraftConv<16>>;
    return launch_bf16_generic;
}
} // namespace ninfer::ops::detail
