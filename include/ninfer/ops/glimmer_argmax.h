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

/**
 * Op: the argmax of FP32 logit columns whose rows are split over two ranks
 *
 * Three steps: every rank packs its best row per column (glimmer_argmax_pack), one
 * allreduce_sum_f32 of both ranks' pairs gives each rank both, and glimmer_argmax_select takes the
 * better one.
 *
 * Math / indexing (c < C = logits.ne[1]; s in {0, 1}):
 *   glimmer_argmax_pack, on rank `rank`, whose logits are the rows first_row, first_row + 1, ... of
 *   the complete columns: with v the row glimmer_argmax_f32(logits, domain) finds,
 *   pairs[., rank, c] = (logits[v,c], first_row + v), or (0, -1) when no logit is finite, and
 *   pairs[., 1 - rank, c] = (0, 0).
 *   glimmer_argmax_select, on the sum of both ranks' pairs: out[c] = the row of the larger value,
 *   the lower row of equal values; out[c] is left unchanged when neither rank has a row.
 *
 * Logical shapes:
 *   logits [physical_rows, C] with physical_rows >= domain >= 1; pairs FP32 [2, 2, C]; out [C];
 *   partials as glimmer_argmax_f32.
 *
 * Supported domain:
 *   logits and pairs contiguous FP32, pairs 16-byte aligned; out contiguous I32; first_row >= 0 and
 *   first_row + domain <= 2^24, so that a row is exact in FP32; C >= 1.
 *
 * Numeric:
 *   Exact: x + 0 is exact for every finite x, so the result is glimmer_argmax_f32's over the
 *   complete columns, whose rows of rank 0 come first.
 *
 * Effects:
 *   pack writes pairs and partials, select writes out; nothing overlaps.
 *
 * Execution:
 *   pack two kernels, select one; stream ordered on `stream`, CUDA Graph capturable, no host
 *   synchronization.
 */
void glimmer_argmax_pack(const Tensor& logits, std::int32_t domain, int rank,
                         std::int32_t first_row, Tensor& partials, Tensor& pairs,
                         cudaStream_t stream);
void glimmer_argmax_select(const Tensor& pairs, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops
