#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops {

/**
 * Op: sandwich residual step, a normed branch output added to the residual, then the next norm
 *
 * Math / indexing (k < K = y.ne[0], c over the columns):
 *   r_y[c] = 1 / sqrt(mean_k y[k,c]^2 + post_eps)
 *   n[k,c] = bf16(y[k,c] * r_y[c] * (1 + post_gain[k]))
 *   x[k,c] <- bf16(x[k,c] + n[k,c])
 *   r_x[c] = 1 / sqrt(mean_k x[k,c]^2 + next_eps)                    (over the updated x)
 *   h[k,c] = bf16(x[k,c] * r_x[c] * g[k]),  g = 1 + next_gain if next_offset, else next_gain
 *
 * Logical shapes:
 *   y, x, h [K, C] (any trailing dimensions folded into C); post_gain, next_gain [K].
 *
 * Supported domain:
 *   Contiguous BF16 everywhere; K = 6656; C >= 1; post_eps and next_eps positive and finite.
 *
 * Numeric:
 *   Bit for bit the chain rmsnorm(y, post_gain, post_eps, unit_offset = true) -> residual_add ->
 *   rmsnorm(x, next_gain, next_eps, next_offset) at K = 6656 (ninfer/ops/rmsnorm.h,
 *   ninfer/ops/residual_add.h): each sum of squares in the generic RMSNorm kernel's order, each
 *   rounding at the same point. The FP64 oracle of the chain's Ops bounds it the same way.
 *
 * Effects:
 *   Updates x in place and writes all of h; y and the gains are unchanged. y, x and h must not
 *   overlap, nor x or h a gain.
 *
 * Workspace:
 *   None.
 *
 * Execution:
 *   Stream ordered on `stream`, CUDA Graph capturable, no host synchronization; at C <= 16 a
 *   programmatic dependent launch that reads only the gains before the previous kernel completes.
 */
void glimmer_norm_residual_norm(const Tensor& y, const Tensor& post_gain, float post_eps, Tensor& x,
                                const Tensor& next_gain, float next_eps, bool next_offset,
                                Tensor& h, cudaStream_t stream);

/**
 * Op: the sandwich residual step of a branch output that is the sum of two operands, the two
 * ranks' partials of a summing all-reduce whose combine it folds in (allreduce_sum_receive,
 * ninfer/ops/allreduce.h)
 *
 * Math / indexing:
 *   y[k,c] = bf16(y0[k,c] + y1[k,c])       (FP32 sum of the two BF16 values, rounded once)
 *   then the one-operand form on y.
 *
 * Logical shapes, supported domain, workspace and execution:
 *   The one-operand form's, with y0 and y1 [K, C] in the place of y.
 *
 * Numeric:
 *   Bit for bit residual_add(y1, y0) (ninfer/ops/residual_add.h: the all-reduce's combine)
 *   followed by the one-operand form on the updated y0.
 *
 * Effects:
 *   Updates x in place and writes all of h; y0, y1 and the gains are unchanged. Neither y0 nor
 *   y1 overlaps x or h; x and h do not overlap each other or a gain.
 */
void glimmer_norm_residual_norm(const Tensor& y0, const Tensor& y1, const Tensor& post_gain,
                                float post_eps, Tensor& x, const Tensor& next_gain, float next_eps,
                                bool next_offset, Tensor& h, cudaStream_t stream);

} // namespace ninfer::ops
