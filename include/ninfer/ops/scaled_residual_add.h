#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

/**
 * Op: residual update scaled per feature (LayerScale), in place.
 *
 * Math: for d in [0,D) and t in [0,T),
 *
 *   x[d,t] <- BF16(x[d,t] + BF16(gamma[d] * update[d,t]))
 *
 * where BF16 is one round-to-nearest-even rounding of the exact value. Both roundings are
 * semantic: the scaled update is a BF16 value before the sum, as in a module that multiplies and
 * then adds in BF16.
 *
 * Logical shapes: gamma is contiguous BF16 [D]; update and x are contiguous BF16 [D,T] with the
 * same shape. D, T >= 1.
 *
 * Numeric: finite inputs whose product and sum stay in the normal BF16 range give an exactly
 * defined result; the oracle evaluates the formula in FP64 with the two roundings and compares
 * the bits.
 *
 * Effects: updates every element of x; gamma and update are unchanged and overlap neither x nor
 * each other.
 *
 * Workspace: none.
 */
void scaled_residual_add(const Tensor& gamma, const Tensor& update, Tensor& x, cudaStream_t stream);

} // namespace ninfer::ops
