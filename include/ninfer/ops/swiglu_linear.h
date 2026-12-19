#pragma once

// ninfer::ops - SwiGLU of a gate|up projection followed by a Linear (an FFN's down projection).

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * Whether swiglu_linear() registers the format and the [output_rows,input_rows] weight shape (the
 * profiles below). It reports no workspace and launches nothing.
 */
[[nodiscard]] bool swiglu_linear_registered(QType qtype, std::int32_t output_rows,
                                            std::int32_t input_rows);

/**
 * Returns the transient capacity swiglu_linear() requires under `policy` for every T in the
 * inclusive [min_tokens,max_tokens] interval. Unregistered profiles and invalid intervals throw.
 */
[[nodiscard]] std::size_t
swiglu_linear_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                       std::int32_t input_rows, LinearPolicy policy,
                                       std::int32_t min_tokens, std::int32_t max_tokens);

/**
 * Op: swiglu_linear
 *
 * Math / indexing:
 *   K = input_rows; u[i,t] = silu_mul(gate_up[i,t], gate_up[K+i,t]) for i < K;
 *   out = linear(u, weight, policy).
 *   u is a semantic rounding seam: it is the BF16 value silu_mul() stores for that gate and up, so
 *   out has the bits of silu_mul() followed by linear() under the same policy.
 *
 * Logical shapes / supported domain:
 *   T may be any positive value. The registered profile is NVFP4 BlockScaleK16M128x4 weight
 *   [6656,9984], gate_up [19968,T], out [6656,T]: one device's down projection of a dense FFN of
 *   intermediate width 19968 over hidden 6656 at two devices (the weight's input columns are that
 *   device's block, gate_up its gate|up projection). gate_up and out are contiguous, 16-byte
 *   aligned BF16; gate rows [0,K) precede their matching up rows [K,2K).
 *
 * Numeric:
 *   linear()'s on u: the oracle evaluates the Linear in FP64 from u as silu_mul() stores it.
 *   Under AllowA4 past the decode widths the A4 quantizer forms u from gate_up itself; u is then
 *   never stored, and its bits are those silu_mul() would store.
 *
 * Effects:
 *   Writes the full output; gate_up/weight and out must not alias.
 *
 * Workspace:
 *   Caller-owned transient storage reported by swiglu_linear_workspace_capacity_bytes(), scoped to
 *   the call: the quantized activations on A4 routes, u and linear()'s own storage otherwise.
 *   There is no persistent state side effect.
 */
void swiglu_linear(const Tensor& gate_up, const Weight& weight, Tensor& out, LinearPolicy policy,
                   WorkspaceArena& ws, cudaStream_t stream);

} // namespace ninfer::ops
