#pragma once

#include "ops/linear/bf16/bf16_launch.h"

namespace ninfer::ops::detail {

[[nodiscard]] Bf16Launch select_bf16_n14336_k5120(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n5120_k6144(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n256_k5120(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_n5120_k3072(std::int32_t tokens);

// Qwen3.8-Flash-Next BF16 projections (shapes/qwen4_exp.cu): hyper-connection Down(+inject) and
// Up, and the dense [Rows, K] family (MTP dense layer, PLE key|value parent).
[[nodiscard]] Bf16Launch select_bf16_qwen4_hc_down(std::int32_t tokens);
[[nodiscard]] Bf16Launch select_bf16_qwen4_hc_up(std::int32_t tokens);
template <int Rows, int K>
[[nodiscard]] Bf16Launch select_bf16_qwen4_dense(std::int32_t tokens);

// Inkling 2 Mini BF16 projections (shapes/inkling2.cu): the generic GEMV's arithmetic at T <= 16.
template <int Rows, int K>
[[nodiscard]] Bf16Launch select_bf16_inkling2(std::int32_t tokens);

// Mistral 5 Nano BF16 projections (shapes/mistral5.cu): the arithmetic of the generic route at
// every T, on tensor cores at prefill widths.
template <int Rows, int K>
[[nodiscard]] Bf16Launch select_bf16_mistral5(std::int32_t tokens);
// Mistral 5's Pixtral vision tower (shapes/mistral5.cu): the same arithmetic, on tensor cores
// at the widths of an image's patches.
template <int Rows, int K>
[[nodiscard]] Bf16Launch select_bf16_mistral5_vision(std::int32_t tokens);

// Generic BF16 A16 linear (bf16_generic.cu) for every shape the registry does not name.
void launch_bf16_generic(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);

// The generic kernels with bias [N] added before the output rounding (bf16_generic_bias.cu).
void launch_bf16_generic_bias(const Tensor& x, const Weight& w, const Tensor& bias, Tensor& out,
                              cudaStream_t stream);

// A BF16 projection with a fused bias [N].
using Bf16BiasLaunch = void (*)(const Tensor& x, const Weight& w, const Tensor& bias, Tensor& out,
                                cudaStream_t stream);
// Muse Glimmer's image tower (shapes/glimmer.cu): the generic bias route's bits, on tensor cores at
// the widths of an image's patches. Rows are multiples of 128 and K of 64.
[[nodiscard]] Bf16BiasLaunch select_bf16_glimmer_vision_bias(std::int32_t tokens);
// The convolutions of its drafter (shapes/glimmer.cu), on tensor cores at the width of a block.
[[nodiscard]] Bf16Launch select_bf16_glimmer_draft_conv(std::int32_t tokens);

} // namespace ninfer::ops::detail
