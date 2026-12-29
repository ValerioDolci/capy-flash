#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

// Linear over the split planes of a BF16 matrix (QType::BF16_SPLIT12), with the bits of ops::linear
// over the words themselves at every T, as long as a listed word over its row's scale and the sums
// over it stay normal FP32 numbers (common/split_bf16.cuh). Registered: Mistral 5's GDP input
// parent [18528|9264, 3072], GDP output [3072, 1536|768] and latent MoE down [768, 3072] and up
// [3072, 768]; other shapes throw.
//
// Up to 384 columns the kernels read the planes in place: a GEMV where the BF16 route is one (T <=
// 16), tensor cores beyond. Wider calls run the BF16 route of the shape over the matrix unpacked a
// slice of rows at a time into the workspace: a slice stays in the L2 between the two kernels, so
// that DRAM serves the planes only.
//
// `beside`: ops::linear_beside, which the GEMV of the latent MoE down takes up.
[[nodiscard]] std::size_t split_linear_workspace_bytes(std::int32_t n, std::int32_t k,
                                                       std::int32_t max_tokens);
void split_linear_dispatch(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena* workspace,
                           cudaStream_t stream, bool beside = false);

} // namespace ninfer::ops::detail
