#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/** Bytes of the `partials` buffer glimmer_argmax_f32 needs for `columns` columns. */
[[nodiscard]] std::size_t glimmer_argmax_partial_bytes(std::int32_t columns);

/**
 * Op: argmax of FP32 logit columns over a vocabulary prefix, on many blocks per column
 *
 * Math / indexing (c < C = logits.ne[1]):
 *   out[c] = min { v < domain : logits[v,c] finite and logits[v,c] = max over the finite
 *            logits[u,c], u < domain }; out[c] is left unchanged when no logit of the column is
 *            finite.
 *
 * Logical shapes:
 *   logits [physical_rows, C] with physical_rows >= domain >= 1; out [C]; partials a byte buffer
 *   of at least glimmer_argmax_partial_bytes(C).
 *
 * Supported domain:
 *   logits contiguous FP32; out contiguous I32; partials contiguous; C >= 1.
 *
 * Numeric:
 *   Exact: the same result as greedy_argmax_f32 without configs (ninfer/ops/m5_head.h).
 *
 * Effects:
 *   Writes out (the columns with a finite logit) and partials; nothing overlaps.
 *
 * Workspace:
 *   partials, owned by the caller, scoped to the call.
 *
 * Execution:
 *   Two kernels (block maxima, then one block per column), stream ordered on `stream`, CUDA
 *   Graph capturable, no host synchronization.
 */
void glimmer_argmax_f32(const Tensor& logits, std::int32_t domain, Tensor& partials, Tensor& out,
                        cudaStream_t stream);

} // namespace ninfer::ops
