#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <span>

namespace ninfer::ops {

// One normalized read of the wide residual (see wide_residual_step).
struct WideRead {
    const Tensor& read_logit;  // FP32 [3]
    const Tensor& norm_weight; // BF16 [H]
    Tensor& out;               // BF16 [H,T]
};

// The gains of one write into the wide residual (see wide_residual_step).
struct WideWrite {
    const Tensor& write_logit;     // FP32 [3]
    const Tensor& retention_logit; // FP32 [3]
};

/**
 * Op: wide_residual_init
 *
 * Math / indexing (h < H, s < 3, t < T):
 *   streams[h,s,t] = f32(e[h,t])
 *
 * Logical shapes:
 *   e [H,T]; streams [H,3,T]. H a multiple of 8 in [8, 16384], T >= 1.
 *
 * Supported domain:
 *   e contiguous BF16; streams contiguous FP32; both 16-byte aligned.
 *
 * Numeric:
 *   Exact (BF16 widens to FP32 without rounding).
 *
 * Effects:
 *   Writes all of streams, which does not overlap e.
 *
 * Workspace:
 *   None.
 *
 * Execution:
 *   Stream ordered on `stream`, CUDA Graph capturable, no host synchronization.
 */
void wide_residual_init(const Tensor& e, Tensor& streams, cudaStream_t stream);

/**
 * Op: wide_residual_step
 *
 * Math / indexing (per column t < T; S = streams):
 *   Optional write (write != null):
 *     u[h]        = f32(u0[h,t]) + f32(u1[h,t])        (u1 null: u[h] = f32(u0[h,t]))
 *     ret_s       = 1 - 0.1 * sigmoid(-retention_logit[s])
 *     g_s         = 2 * sigmoid(write_logit[s])
 *     S[h,s,t]   <- ret_s * S[h,s,t] + g_s * u[h]       (s < 3)
 *   Then, for every read i (reads[i] = {read_logit, norm_weight, out}), from the updated S:
 *     m_i[h]      = sum_{s<3} sigmoid(read_logit[s]) * S[h,s,t]
 *     out_i[h,t]  = bf16( m_i[h] / sqrt((1/H) sum_h m_i[h]^2 + eps) * f32(norm_weight[h]) )
 *   sigmoid(x) = 1 / (1 + exp(-x)). The read weights are not normalized.
 *
 * Logical shapes:
 *   streams [H,3,T]; u0, u1 [H,T]; logits [3]; norm_weight [H]; out [H,T]. H a multiple of 8 in
 *   [8, 16384], T >= 1, reads.size() in {1, 2}.
 *
 * Supported domain:
 *   streams contiguous FP32; u0, u1, norm_weight, out contiguous BF16 and 16-byte aligned (as is
 *   streams); logits contiguous FP32; eps finite and positive. write == null requires u0 == null
 * and u1 == null; write != null requires u0 != null.
 *
 * Numeric:
 *   S stays FP32. The oracle evaluates the formulas in FP64 from the represented inputs and the
 *   represented FP32 streams: the updated S is compared pointwise on the scale
 *   |ret_s * S| + |g_s * u|, and each out_i is that FP64 value rounded once to BF16 (no rounding of
 *   m_i). Reduction order and private precision are implementation choices.
 *
 * Effects:
 *   With a write, every element of streams is replaced by its update; without one, streams is
 *   unchanged. Writes all of every out_i. The out_i are pairwise disjoint and overlap no input and
 *   not streams; inputs overlap neither streams nor any out_i.
 *
 * Workspace:
 *   None.
 *
 * Execution:
 *   Stream ordered on `stream`, CUDA Graph capturable, no host synchronization.
 */
void wide_residual_step(Tensor& streams, const Tensor* u0, const Tensor* u1, const WideWrite* write,
                        std::span<const WideRead> reads, float eps, cudaStream_t stream);

} // namespace ninfer::ops
