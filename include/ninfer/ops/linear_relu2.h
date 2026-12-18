#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

inline constexpr float kRelu2Cap = 16.0F;

/**
 * Returns the transient arena capacity linear_relu2 requires for an [n,k] weight at every T in the
 * inclusive interval [min_tokens, max_tokens]; zero when the private route needs no transient
 * storage. Throws for an unregistered shape or an invalid interval.
 */
[[nodiscard]] std::size_t linear_relu2_workspace_bytes(std::int32_t n, std::int32_t k,
                                                       std::int32_t min_tokens,
                                                       std::int32_t max_tokens);

/**
 * Op: linear_relu2 (projection followed by the capped squared ReLU)
 *
 * Math / indexing (n < N, t < T, cap = kRelu2Cap):
 *   a[n,t]   = sum_{k<K} W[n,k] * f32(x[k,t])
 *   out[n,t] = bf16( relu(cap * tanh(a[n,t] / cap))^2 )
 *   W is the exact decode of the stored weight; relu(y) = max(y, 0).
 *
 * Logical shapes:
 *   x [K,T]; W [N,K]; out [N,T]; T >= 1. Registered (N,K): (4096,3072), (2048,3072) (shared
 *   expert up, one rank at TP1 | TP2) and (12288,3072), (6144,3072) (dense FFN up).
 *
 * Supported domain:
 *   x and out contiguous BF16. W is MXFP8_E4M3FN_G32_UE8M0 in layout BlockScaleK32 (UE8M0 scale
 *   per 32 columns), as accepted by ops::linear. Activations are consumed as BF16 (A16).
 *
 * Numeric:
 *   The oracle exact-decodes W and evaluates the formula in FP64 from the represented inputs; a is
 *   not rounded before the activation. The BF16 out is compared with that value. Accumulator,
 *   staging and reduction order are implementation choices.
 *
 * Effects:
 *   Writes all of out; out overlaps neither x nor the weight planes.
 *
 * Workspace:
 *   Caller-owned transient storage reported by linear_relu2_workspace_bytes, scoped to the call.
 *
 * Execution:
 *   Stream ordered on `stream`, CUDA Graph capturable, no host synchronization.
 */
void linear_relu2(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& workspace,
                  cudaStream_t stream);

} // namespace ninfer::ops
