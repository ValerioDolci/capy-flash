#pragma once

// The pre-norm transformer block of an image tower, shared by the model families:
//
//   h = norm(x); q|k|v = qkv(h); rope(q, k); a = attention over each run of equal segments
//   x = x + residual(output(a))
//   h = norm(x); x = x + residual(down(activation(up(h))))
//
// What differs between the towers is named in an EncoderBlockSpec. Each tower declares one as a
// constant and passes it as a template argument, so a spec compiles to exactly the Op calls of its
// tower: no branch, table or indirect call is left in an encode. Sizes and constants that the
// checkpoint's configuration states are run-time values (EncoderBlockGeometry), and the operands
// are the caller's views, wherever its weights live (resident or in a streaming slot).

#include "core/arena.h"
#include "core/nvtx.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "models/vision/attention_run.h"
#include "ninfer/ops/add_bias.h"
#include "ninfer/ops/gelu.h"
#include "ninfer/ops/layer_norm.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/scaled_residual_add.h"
#include "ninfer/ops/silu_mul.h"
#include "ninfer/ops/softmax_attention.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::models::vision {

enum class EncoderNorm : std::uint8_t {
    Layer, // layer_norm with weight and bias
    Rms,   // rmsnorm with weight
};

enum class EncoderProjection : std::uint8_t {
    Plain,          // linear, A16, no bias
    Biased,         // linear, A16, the bias in the FP32 accumulator: one rounding
    PolicyThenBias, // linear with the operand's policy and scratch, then add_bias: two roundings
};

enum class EncoderRope : std::uint8_t {
    RotateHalf, // rope over the whole head
    Axial,      // rope_axial_2d
    Pixtral,    // rope_pixtral_2d
};

enum class EncoderActivation : std::uint8_t {
    GeluTanh,
    GeluExact,
    SiluGate, // up holds the gate rows, then the up rows: silu(gate) * up
};

enum class EncoderResidual : std::uint8_t {
    Plain,  // x + y
    Scaled, // x + bf16(scale * y)
};

struct EncoderBlockSpec {
    EncoderNorm norm;
    EncoderProjection projection;
    EncoderRope rope;
    EncoderActivation activation;
    EncoderResidual residual;
    // Columns of an MLP pass (the up projection's output of a pass is what the wide region holds);
    // 0: every column in one pass.
    std::int32_t mlp_columns = 0;
};

struct EncoderBlockGeometry {
    std::int32_t width     = 0; // Hv
    std::int32_t heads     = 0;
    std::int32_t mlp_width = 0; // F
    float norm_eps         = 0.0F;
    float rope_theta       = 0.0F;

    [[nodiscard]] std::int32_t head_dim() const { return width / heads; }
};

// Operands a spec does not use stay empty.
struct EncoderNormOperands {
    Tensor weight, bias; // BF16 [Hv]
};

struct EncoderLinearOperands {
    Weight weight;
    Tensor bias;
    ops::LinearPolicy policy{};
    DeviceSpan scratch{};
};

struct EncoderAttentionOperands {
    EncoderNormOperands norm;
    EncoderLinearOperands qkv, output; // [3 Hv, Hv] (q|k|v rows), [Hv, Hv]
    Tensor scale;                      // BF16 [Hv]
};

struct EncoderMlpOperands {
    EncoderNormOperands norm;
    EncoderLinearOperands up, down; // [F, Hv] ([2 F, Hv] for SiluGate), [Hv, F]
    Tensor scale;                   // BF16 [Hv]
};

template <EncoderBlockSpec kSpec>
void encoder_norm(const Tensor& x, const EncoderNormOperands& w, float eps, Tensor& out,
                  cudaStream_t stream) {
    if constexpr (kSpec.norm == EncoderNorm::Layer) {
        ops::layer_norm(x, w.weight, w.bias, eps, out, stream);
    } else {
        ops::rmsnorm(x, w.weight, eps, false, out, stream);
    }
}

template <EncoderBlockSpec kSpec>
void encoder_project(const Tensor& x, const EncoderLinearOperands& w, Tensor& out,
                     cudaStream_t stream) {
    if constexpr (kSpec.projection == EncoderProjection::Plain) {
        ops::linear(x, w.weight, out, stream);
    } else if constexpr (kSpec.projection == EncoderProjection::Biased) {
        ops::linear(x, w.weight, w.bias, out, stream);
    } else {
        WorkspaceArena scratch(w.scratch);
        ops::linear(x, w.weight, out, w.policy, scratch, stream);
        ops::add_bias(w.bias, out, stream);
    }
}

template <EncoderBlockSpec kSpec>
void encoder_residual(const Tensor& y, const Tensor& scale, Tensor& x, cudaStream_t stream) {
    if constexpr (kSpec.residual == EncoderResidual::Scaled) {
        ops::scaled_residual_add(scale, y, x, stream);
    } else {
        ops::residual_add(y, x, stream);
    }
}

// The attention half of block `index`, x BF16 [Hv, T] in place. `positions` I32 [T, 2]; `branch`
// BF16 [Hv, T] and `wide` (BF16 [3 Hv, T]) are scratch.
template <EncoderBlockSpec kSpec>
void encoder_attention(const EncoderBlockGeometry& g, const EncoderAttentionOperands& w,
                       const Tensor& positions, std::span<const AttentionRun> runs, Tensor& x,
                       Tensor& branch, void* wide, std::size_t index, cudaStream_t stream) {
    nvtx::ScopedRange range(nvtx::Name::VisionAttention, nvtx::Category::Attention, index);
    const std::int32_t T = x.ne[1], D = g.head_dim(), heads = g.heads;
    encoder_norm<kSpec>(x, w.norm, g.norm_eps, branch, stream);
    Tensor qkv(wide, DType::BF16, {3 * g.width, T});
    encoder_project<kSpec>(branch, w.qkv, qkv, stream);
    // q, k and v: the three [D, heads] blocks of every q|k|v column.
    auto* base               = static_cast<std::byte*>(wide);
    const std::size_t stride = static_cast<std::size_t>(g.width) * 2;
    Tensor q(base, DType::BF16, {D, heads, T});
    Tensor k(base + stride, DType::BF16, {D, heads, T});
    Tensor v(base + 2 * stride, DType::BF16, {D, heads, T});
    q.nb[2] = k.nb[2] = v.nb[2] = qkv.nb[1];
    if constexpr (kSpec.rope == EncoderRope::RotateHalf) {
        ops::rope(positions, D, g.rope_theta, q, k, stream);
    } else if constexpr (kSpec.rope == EncoderRope::Axial) {
        ops::rope_axial_2d(positions, g.rope_theta, q, k, stream);
    } else {
        ops::rope_pixtral_2d(positions, g.rope_theta, q, k, stream);
    }
    const float scale     = static_cast<float>(1.0 / std::sqrt(static_cast<double>(D)));
    const Tensor attended = branch.view({D, heads, T});
    for (const AttentionRun& run : runs) {
        Tensor out = attended.slice(2, run.first, run.count);
        ops::packed_softmax_attention(
            q.slice(2, run.first, run.count), k.slice(2, run.first, run.count),
            v.slice(2, run.first, run.count), {D, heads, heads}, scale, run.length, out, stream);
    }
    Tensor projected(wide, DType::BF16, {g.width, T});
    encoder_project<kSpec>(branch, w.output, projected, stream);
    encoder_residual<kSpec>(projected, w.scale, x, stream);
}

// The MLP half of block `index`, x BF16 [Hv, T] in place. `branch` BF16 [Hv, T] and `wide` (the
// activations of one pass: BF16 [F, columns], or [3 F, columns] for SiluGate) are scratch.
template <EncoderBlockSpec kSpec>
void encoder_mlp(const EncoderBlockGeometry& g, const EncoderMlpOperands& w, Tensor& x,
                 Tensor& branch, void* wide, std::size_t index, cudaStream_t stream) {
    nvtx::ScopedRange range(nvtx::Name::VisionMlp, nvtx::Category::PostMixer, index);
    const std::int32_t T = x.ne[1], F = g.mlp_width;
    const std::int32_t pass = kSpec.mlp_columns == 0 ? T : kSpec.mlp_columns;
    for (std::int32_t first = 0; first < T; first += pass) {
        const std::int32_t n = std::min(pass, T - first);
        Tensor xs            = x.slice(1, first, n);
        Tensor h             = branch.slice(1, first, n);
        encoder_norm<kSpec>(xs, w.norm, g.norm_eps, h, stream);
        if constexpr (kSpec.activation == EncoderActivation::SiluGate) {
            Tensor gate_up(wide, DType::BF16, {2 * F, n});
            encoder_project<kSpec>(h, w.up, gate_up, stream);
            Tensor product(static_cast<std::byte*>(wide) + gate_up.bytes(), DType::BF16, {F, n});
            ops::silu_mul(gate_up.slice(0, 0, F), gate_up.slice(0, F, F), product, stream);
            encoder_project<kSpec>(product, w.down, h, stream);
        } else {
            Tensor up(wide, DType::BF16, {F, n});
            encoder_project<kSpec>(h, w.up, up, stream);
            ops::gelu(up,
                      kSpec.activation == EncoderActivation::GeluTanh ? ops::GeluMode::Tanh
                                                                      : ops::GeluMode::Exact,
                      stream);
            encoder_project<kSpec>(up, w.down, h, stream);
        }
        encoder_residual<kSpec>(h, w.scale, xs, stream);
    }
}

} // namespace ninfer::models::vision
