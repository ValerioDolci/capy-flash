#pragma once

#include "core/tensor.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/split_bf16.h"

#include <cstdint>

#include <cuda_runtime.h>

namespace ninfer::ops {

/**
 * Op: output head with FP32 logits (Mistral 5)
 *
 * Math / indexing (v < V = weight.n, t < T = x.ne[1], k < K = weight.k):
 *   out[v,t] = sum_k float(weight[v,k]) * float(x[k,t])        (no rounding of the result)
 *
 * Logical shapes:
 *   weight [V,K] (row v contiguous over k), x [K,T], out [V,T].
 *
 * Supported domain:
 *   weight split BF16 planes (ops/split_bf16.h) of V rows, K = 3072; x contiguous BF16, 16-byte
 *   aligned; out contiguous FP32; T >= 1.
 *
 * Numeric:
 *   The oracle evaluates the sum in FP64 from the BF16 words of weight and x; out is the FP32
 *   accumulation (FMA in a private order, the same for every row, column and T), error of a few
 *   FP32 ulp of the sum of |terms|.
 *
 * Effects:
 *   Writes all of out; out overlaps no input. Up to 8 columns read the weight once; wider calls
 *   read it once per 8 columns, FMA-bound past 8.
 *
 * Workspace:
 *   None.
 *
 * Execution:
 *   Stream ordered on `stream`, CUDA Graph capturable.
 */
void head_f32(const SplitBf16& weight, const Tensor& x, Tensor& out, cudaStream_t stream);

/**
 * Op: greedy token of FP32 logits, as sample() selects it for a greedy row
 *
 * Math / indexing (column b < B = logits.ne[1], v < token_domain):
 *   with configs: rows b with configs[b].temperature <= 0 only, c_v = configs[b].token_counts[v]
 *   (0 without counts), legal v per configs[b].mask (position 0; all without words):
 *     adjusted_v = logits[v,b] - presence_penalty * (c_v > 0) - frequency_penalty * c_v
 *     out[b]     = min argmax over legal v with finite adjusted_v
 *   without configs (null): every row, adjusted_v = logits[v,b], every v legal.
 *   Rows with temperature > 0, and rows without a finite legal candidate, keep out[b].
 *
 * Logical shapes:
 *   logits [physical_rows,B] with physical_rows >= token_domain >= 1; out [B]; configs a
 *   device-resident SamplingConfig[B] array or null.
 *
 * Supported domain:
 *   logits contiguous FP32; out contiguous I32.
 *
 * Numeric:
 *   Exact (comparisons of the FP32 adjusted values computed as above).
 *
 * Effects:
 *   Writes out[b] of the selected rows only.
 *
 * Workspace:
 *   None.
 *
 * Execution:
 *   Stream ordered on `stream`, CUDA Graph capturable.
 */
void greedy_argmax_f32(const Tensor& logits, const SamplingConfig* configs,
                       std::int32_t token_domain, Tensor& out, cudaStream_t stream);

/**
 * Op: FP32 -> BF16 copy
 *
 *   out[i] = bf16_rne(x[i]) over every element; x and out contiguous with the same numel.
 *   Stream ordered, CUDA Graph capturable, no workspace; out overlaps no input.
 */
void convert_f32_to_bf16(const Tensor& x, Tensor& out, cudaStream_t stream);

/**
 * Op: two FP32 row blocks into one
 *
 *   destination [rows0 + rows1, C]: column c is first's column c then second's column c.
 *   first [rows0, C], second [rows1, C], destination contiguous FP32 on the stream's device, no
 *   overlap. A kernel (not two pitched copies), so a captured node updates in place.
 */
void concat_rows_f32(const Tensor& first, const Tensor& second, Tensor& destination,
                     cudaStream_t stream);

} // namespace ninfer::ops
