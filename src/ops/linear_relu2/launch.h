#pragma once

// ninfer::ops::detail - private launch prototype for linear_relu2.

#include "core/tensor.h"
#include "ops/linear/mxfp8/mxfp8_operands.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void linear_relu2_mxfp8_launch(const Mxfp8LinearOperands& operands, Tensor& out,
                               cudaStream_t stream);

} // namespace ninfer::ops::detail
