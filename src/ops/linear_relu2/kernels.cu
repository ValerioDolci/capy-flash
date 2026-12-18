// Implements: include/ninfer/ops/linear_relu2.h
// The MXFP8 A16 GEMV and MMA routes of ops::linear (src/ops/linear/mxfp8/), instantiated with an
// output that applies relu(cap * tanh(a / cap))^2 to the FP32 accumulator before its single BF16
// rounding. Route selection is the one of ops::linear, so the accumulator a carries the same bits
// as ops::linear with an FP32 output on the same problem.
#include "ops/linear_relu2/launch.h"

#include "ninfer/ops/linear_relu2.h"
#include "ops/linear/mxfp8/mxfp8_gemv.cuh"
#include "ops/linear/mxfp8/mxfp8_mma.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

struct Relu2Bf16Output {
    __nv_bfloat16* data;
    std::int32_t rows;

    __device__ __forceinline__ void store(int row, int token, float value) const {
        const float capped = fmaxf(kRelu2Cap * tanhf(value / kRelu2Cap), 0.0F);
        data[static_cast<std::int64_t>(token) * rows + row] = __float2bfloat16_rn(capped * capped);
    }
};

} // namespace

void linear_relu2_mxfp8_launch(const Mxfp8LinearOperands& operands, Tensor& out,
                               cudaStream_t stream) {
    const Relu2Bf16Output output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]};
    if (mxfp8_uses_gemv(operands.rows, operands.tokens)) {
        launch_mxfp8_a16_gemv_output(operands, output, stream);
    } else {
        launch_mxfp8_a16_mma_output(operands, output, stream);
    }
}

} // namespace ninfer::ops::detail
