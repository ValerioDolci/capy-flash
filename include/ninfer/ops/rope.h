#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstdint>
#include <vector>

namespace ninfer::ops {

/**
 * Applies split-half NeoX RoPE in place. For pair i in [0,rotary_dim/2), angle phi(i,t), and
 * each head:
 *
 *   ideal[i]              = x[i] * cos(phi) - x[i+R/2] * sin(phi)
 *   ideal[i+rotary_dim/2] = x[i+R/2] * cos(phi) + x[i] * sin(phi).
 *
 * Dimensions [rotary_dim,head_dim) are unchanged. Supported modes are:
 *
 * - Text 1-D: positions I32 [T], either head_dim=256 with even 0<rotary_dim<=256, or the
 *   DFlash full-head domain head_dim=rotary_dim=128; phi=positions[t]*theta^(-2*i/rotary_dim).
 * - Text MRoPE: positions I32 [T,3], head_dim=256, rotary_dim=64; pair i uses axis i%3 with
 *   the same frequency as Text 1-D.
 * - Vision 2-D: positions I32 [T,2], head_dim=rotary_dim=72; pairs 0..17 use axis 0 and pairs
 *   18..35 use axis 1, each with local frequency theta^(-2*(i%18)/36). Also head_dim=rotary_dim=96
 *   (Q/K pair form, 16 heads each, theta=1e4, 4-byte-aligned rows only): pairs 0..23 use axis 0
 *   and pairs 24..47 use axis 1, each with local frequency theta^(-2*(i%24)/48).
 *
 * With a YaRN table installed on the device (rope_install_text_yarn below) for this rotary_dim and
 * theta, both Text modes take phi(i,t) = positions[axis(i),t] * inv_freq[i] (the FP32 product)
 * from the table, with the same axes, and multiply cos(phi) and sin(phi) by its attention factor.
 *
 * positions is contiguous and theta is positive and finite. Q/K tensors are BF16
 * [head_dim,heads,T] with positive head counts, contiguous head features and heads, and an optional
 * padded token stride. The registered optimized domains are D256/R64 Text Q/K head geometries
 * 24/4 and 16/2, D128/R128 1-D Text geometry 32/8, plus Vision geometry 16/16. q and k must not
 * overlap one another or positions. The Op mutates only dimensions [0,rotary_dim) of the supplied
 * Q/K tensor storage. The oracle evaluates the rotated dimensions naively in FP64 from the
 * represented inputs. The updated BF16 values are promoted and compared directly with that result;
 * output storage rounding belongs to the Op's numerical criterion, not the oracle. Unrotated
 * dimensions remain bit-exact. Private kernel arithmetic is implementation-defined. The Op uses no
 * workspace; its only persistent state is the YaRN table.
 */
void rope(const Tensor& positions, int rotary_dim, float theta, Tensor& q, Tensor& k,
          cudaStream_t stream);

// Single-tensor form with the same formula and storage contract. The head count comes directly
// from x; Q versus K role does not change the transformation.
void rope(const Tensor& positions, int rotary_dim, float theta, Tensor& x, cudaStream_t stream);

/**
 * Op: axial 2-D RoPE over adjacent interleaved pairs, in place.
 *
 * Math / indexing: for every Q/K head, token t and feature pair j in [0,32),
 *
 *   ideal[2j]   = x[2j] * cos(phi) - x[2j+1] * sin(phi)
 *   ideal[2j+1] = x[2j+1] * cos(phi) + x[2j] * sin(phi)
 *   phi         = positions[axis(j),t] * theta^(-2*(j mod 16)/32),
 *
 * with axis(j) = 1 (width) for j < 16 and axis(j) = 0 (height) for j >= 16.
 *
 * Logical shapes: positions is contiguous I32 [T,2], stored axis-major
 * (positions[axis*T + t]), T >= 1. q and k are BF16 [64,16,T] with contiguous features and heads,
 * 4-byte-aligned data and an optional padded token stride (for example the q and k views of one
 * q|k|v parent [3072,T]).
 *
 * Supported domain: head_dim = rotary_dim = 64 (every feature rotates), 16 Q and 16 K heads,
 * theta positive and finite.
 *
 * Numeric: the frequencies are the exact values theta^(-2*(j mod 16)/32) in FP32, not rounded to
 * BF16; angle, sine and cosine are FP32 and each output takes one BF16 rounding. Position (0,0)
 * leaves its row bit-exact. The oracle evaluates ideal in FP64 from the represented inputs.
 *
 * Effects: rotates q and k in place; their token padding and positions are unchanged. q, k and
 * positions do not overlap.
 *
 * Workspace: none.
 */
void rope_axial_2d(const Tensor& positions, float theta, Tensor& q, Tensor& k, cudaStream_t stream);

/**
 * Op: Pixtral's axial 2-D RoPE (Mistral 5's vision tower) over adjacent interleaved pairs, in
 * place.
 *
 * Math / indexing: with b_i = theta^(-2i/128), i in [0,64), for every Q/K head, token t and feature
 * pair j in [0,64),
 *
 *   ideal[2j]   = x[2j] * cos(phi) - x[2j+1] * sin(phi)
 *   ideal[2j+1] = x[2j+1] * cos(phi) + x[2j] * sin(phi)
 *   phi         = positions[0,t] * b_(2j)            for j < 32  (row, Pixtral's freqs[::2])
 *               = positions[1,t] * b_(2(j-32)+1)     for j >= 32 (column, freqs[1::2]).
 *
 * Logical shapes: positions is contiguous I32 [T,2], stored axis-major (positions[axis*T + t]:
 * axis 0 the patch row, axis 1 the patch column), T >= 1. q and k are BF16 [128,16,T] with
 * contiguous features and heads, 4-byte-aligned data and an optional padded token stride.
 *
 * Supported domain: head_dim = rotary_dim = 128, 16 Q and 16 K heads, theta positive and finite.
 *
 * Numeric: frequencies in FP32 from FP64 on the host; angle, sine and cosine FP32; one BF16
 * rounding per output. Position (0,0) leaves its row bit-exact.
 *
 * Effects: rotates q and k in place; q, k and positions do not overlap. Workspace: none.
 */
void rope_pixtral_2d(const Tensor& positions, float theta, Tensor& q, Tensor& k,
                     cudaStream_t stream);

/**
 * YaRN for Text RoPE, as Hugging Face rope_type "yarn": with factor > 1, computes the inverse
 * frequencies and the attention factor of rotary_dim 64 (ops/kernel/yarn.h) and puts them in the
 * constant memory of each of `devices`. From then on every Text RoPE of this rotary_dim and theta
 * takes them: rope above, rmsnorm_rope_text_shard and the QSA indexer (sparse_attention.h); such
 * a launch on a device not in `devices` throws. factor <= 1 removes the table: every route is the
 * plain RoPE again, bit for bit. One table per process, set before the launches that use it.
 */
void rope_install_text_yarn(const std::vector<int>& devices, float factor,
                            std::uint32_t original_max_position, int rotary_dim, float theta);

} // namespace ninfer::ops
