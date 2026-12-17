#pragma once

// ninfer::ops::detail - private launch prototype for scaled_residual_add, defined by the CUDA
// launcher.

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

// Assumes operands validated by the wrapper.
void scaled_residual_add_launch(const Tensor& gamma, const Tensor& update, Tensor& x,
                                cudaStream_t stream);

} // namespace ninfer::ops::detail
