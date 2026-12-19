#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * Op: gather of row-scaled NVFP4 table rows into BF16 columns, with an optional weightless RMS norm
 *
 * Math / indexing (c < C = ids.ne[0], d < K = out.ne[0], r = ids[c]):
 *   e[d,c] = e2m1(code[r,d]) * e4m3(scale[r,d/16]) * global_scale
 *   normalize:  out[d,c] = bf16(e[d,c] / sqrt(mean_d(e[d,c]^2) + eps))
 *   otherwise:  out[d,c] = bf16(e[d,c])
 *
 * Logical shapes:
 *   ids [C]; table [K/2 + K/16, V] bytes: row r holds K/2 bytes of E2M1 codes (element 2j in the
 *   low nibble of byte j, element 2j+1 in the high nibble) then K/16 E4M3FN scales, one per 16
 *   consecutive elements (nvfp4_row_e4m3_g16, row_interleaved_v1); out [K, C].
 *
 * Supported domain:
 *   ids contiguous I32, every id in [0, V); table contiguous U8 at a device address or at the
 *   device address of mapped page-locked host memory; out contiguous BF16. K % 16 == 0
 *   (registered K = 6656, V = 202048); C >= 1; global_scale finite; with normalize, eps finite
 *   and > 0 (eps is not read otherwise).
 *
 * Numeric:
 *   e is FP32: the product e2m1 * e4m3 (exact), then one FP32 multiplication by global_scale.
 *   Without normalize, out is bf16_rn(e) bit for bit. With normalize the column is reduced and
 *   scaled privately and rounded once to BF16; the oracle is the FP64 normalized value of the
 *   independently decoded bytes, and each element is within one BF16 ulp of it.
 *
 * Effects:
 *   Writes all of out. out overlaps neither ids nor table; ids and table are unchanged.
 *
 * Workspace:
 *   None.
 *
 * Execution:
 *   Stream ordered on `stream`, CUDA Graph capturable, no host synchronization.
 */
void glimmer_embedding_nvfp4(const Tensor& ids, const Tensor& table, float global_scale,
                             bool normalize, float eps, Tensor& out, cudaStream_t stream);

enum class GlimmerHeadEpilogue : std::uint8_t { CappedF32, RawBf16 };

struct GlimmerHeadParams {
    float multiplier        = 1.0F; // 0.19611613513818404 as FP32 for the target, 1 for the drafter
    float softcap           = 0.0F; // 20 for the target; 0 = none
    std::int32_t valid_rows = 0;    // the rank's real rows; the others are -inf
    GlimmerHeadEpilogue epilogue = GlimmerHeadEpilogue::CappedF32;
};

/**
 * Op: NVFP4 output head with a scaled, optionally soft-capped epilogue
 *
 * Math / indexing (v < Vr = head.n, c < C = x.ne[1], k < K = head.k):
 *   a[v,c] = sum_k W[v,k] * x[k,c],  W[v,k] = e2m1(code[v,k]) * e4m3(scale[v,k/16]) / d_w
 *   CappedF32, softcap > 0:  out[v,c] = softcap * tanh(a[v,c] * multiplier / softcap)
 *   CappedF32, softcap == 0: out[v,c] = a[v,c] * multiplier
 *   RawBf16:                 out[v,c] = bf16(a[v,c] * multiplier)
 *   v >= valid_rows:         out[v,c] = -inf
 *
 * Logical shapes:
 *   x [K, C]; head [Vr, K] (rows are vocabulary entries); out [Vr, C].
 *
 * Supported domain:
 *   x contiguous BF16; head nvfp4 block_scale_k16_m128x4 with one weight divisor d_w; out
 *   contiguous FP32 (CappedF32) or BF16 (RawBf16). K = 6656; Vr in {101120, 202240};
 *   1 <= valid_rows <= Vr; C >= 1; multiplier finite; softcap finite and >= 0, and 0 with RawBf16.
 *
 * Numeric:
 *   W and x are their represented values (W exact in FP32); the contraction accumulates in FP32
 *   in a private order. The multiplier and the soft cap are applied in FP32 after the
 *   contraction, never folded into d_w. CappedF32 has no BF16 rounding; RawBf16 rounds once.
 *   The oracle is the FP64 contraction of the decoded weights with the same FP64 epilogue.
 *   Every column c of a call with C <= 16 has the bits of the same column computed alone.
 *
 * Effects:
 *   Writes all of out, padding rows included. out overlaps neither x nor any weight plane.
 *
 * Workspace:
 *   glimmer_head_workspace_bytes(Vr, min C, max C).
 *
 * Execution:
 *   Stream ordered on `stream`, CUDA Graph capturable, no host synchronization.
 */
void glimmer_head(const Tensor& x, const Weight& head, const GlimmerHeadParams& params,
                  WorkspaceArena& workspace, Tensor& out, cudaStream_t stream);
[[nodiscard]] std::size_t glimmer_head_workspace_bytes(std::int32_t rows, std::int32_t min_tokens,
                                                       std::int32_t max_tokens);

} // namespace ninfer::ops
