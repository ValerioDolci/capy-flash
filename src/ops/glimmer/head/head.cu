#include "ops/glimmer/head/launch.h"

#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/nvfp4/nvfp4_column_stable.cuh"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"
#include "ops/linear/nvfp4/nvfp4_operands.h"
#include "ops/linear/nvfp4/nvfp4_template_launch.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

// The contraction kernels hand every output element to store() as the FP32 value a = sum * (1 /
// d_w); the head's multiplier and soft cap are applied here, in FP32, after that scaling.
struct GlimmerHeadF32Output {
    float* data;
    std::int32_t rows;
    std::int32_t valid_rows;
    float multiplier;
    float softcap;

    __device__ __forceinline__ void store(int row, int token, float value) const {
        float result = -INFINITY;
        if (row < valid_rows) {
            const float scaled = __fmul_rn(value, multiplier);
            result =
                softcap > 0.0F ? __fmul_rn(softcap, tanhf(__fdiv_rn(scaled, softcap))) : scaled;
        }
        data[static_cast<std::int64_t>(token) * rows + row] = result;
    }
};

struct GlimmerHeadBf16Output {
    __nv_bfloat16* data;
    std::int32_t rows;
    std::int32_t valid_rows;
    float multiplier;

    __device__ __forceinline__ void store(int row, int token, float value) const {
        data[static_cast<std::int64_t>(token) * rows + row] =
            row < valid_rows ? __float2bfloat16_rn(__fmul_rn(value, multiplier))
                             : __float2bfloat16_rn(-INFINITY);
    }
};

// The sliced-K MMA at every width: its per-column reduction depends on the K-warp count only
// (nvfp4_a16_sliced_k_mma.cuh, nvfp4_column_stable.cuh). Up to 16 columns eight K warps, so a
// column has the same bits at every width up to 16: one column with one staged activation row and
// four CTAs per SM (CappedF32 448.00 us against 455.66 with 16-row CTAs; ninfer_glimmer_head_bench
// chain on an RTX 5070 Ti, 64 calls in a CUDA graph over cold weights, medians of 5), 2..8 columns
// a token tile of 8 over 32 rows, 9..15 a tile of 16 over 32 rows with 15 staged, 16 the same with
// one stage. Wider calls take four K warps (a partition of K into chains a quarter as long as one
// accumulation over K, as the FP32 output needs) over 64-row tiles of 32 columns, one stage and
// three CTAs per SM: 814 -> 603 us at 17 columns, 1679 -> 1305 us at 64 against two stages, one CTA
// per SM and 64-column tiles beyond 32.
template <int Tokens, int MinBlocksPerSm, int RowTiles, int StageTokens = Tokens>
using Narrow    = nvfp4_column_stable::Schedule<8, Tokens, MinBlocksPerSm, RowTiles, StageTokens>;
using OneColumn = Nvfp4ScheduleInstance<Narrow<8, 4, 1, 1>, kGlimmerHidden, 1, true>;
using Wide =
    Nvfp4ScheduleInstance<Nvfp4A16SlicedKMmaSchedule<4, 32, 3, Cache::ca, Cache::cg,
                                                     Nvfp4ActivationStage::PaddedZero, 1, 4>,
                          kGlimmerHidden>;

template <class Output>
void launch_routes(const Nvfp4A16Operands& p, Output output, cudaStream_t stream) {
    const LinearIdentityEpilogue epilogue{};
    if (p.tokens == 1)
        launch_nvfp4_a16_sliced_k_mma<OneColumn>(p, output, epilogue, stream);
    else if (p.tokens <= 8)
        launch_nvfp4_a16_sliced_k_mma<Nvfp4ScheduleInstance<Narrow<8, 2, 2>, kGlimmerHidden>>(
            p, output, epilogue, stream);
    else if (p.tokens <= 15)
        launch_nvfp4_a16_sliced_k_mma<Nvfp4ScheduleInstance<Narrow<16, 2, 2, 15>, kGlimmerHidden>>(
            p, output, epilogue, stream);
    else if (p.tokens == 16)
        launch_nvfp4_a16_sliced_k_mma<
            Nvfp4ScheduleInstance<nvfp4_column_stable::OneStage<8, 16, 2, 2>, kGlimmerHidden>>(
            p, output, epilogue, stream);
    else
        launch_nvfp4_a16_sliced_k_mma<Wide>(p, output, epilogue, stream);
}

} // namespace

void launch_glimmer_head(const Tensor& x, const Weight& head, const GlimmerHeadParams& params,
                         Tensor& out, cudaStream_t stream) {
    const Nvfp4A16Operands operands = nvfp4_a16_operands(x, head);
    if (params.epilogue == GlimmerHeadEpilogue::CappedF32) {
        launch_routes(operands,
                      GlimmerHeadF32Output{static_cast<float*>(out.data), head.n, params.valid_rows,
                                           params.multiplier, params.softcap},
                      stream);
    } else {
        launch_routes(operands,
                      GlimmerHeadBf16Output{static_cast<__nv_bfloat16*>(out.data), head.n,
                                            params.valid_rows, params.multiplier},
                      stream);
    }
}

} // namespace ninfer::ops::detail
