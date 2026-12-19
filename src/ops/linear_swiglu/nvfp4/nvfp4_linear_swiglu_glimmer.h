#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

// One TP2 rank's gate|up at hidden 6656, FFN 19968: weight [19968,6656] (9984 gate rows over their
// 9984 up rows), out [9984,T]. Gate and up are rounded to BF16 as the [19968,6656] Linear stores
// them and SiLU-multiplied as silu_mul does, so the output has the bits of that Linear followed by
// silu_mul: up to 16 columns in one kernel on the Linear's schedules (the SwiGLU in its epilogue),
// beyond through the Linear into the caller's workspace and silu_mul.
inline constexpr std::int32_t kNvfp4GlimmerGateUpRows      = 19968;
inline constexpr std::int32_t kNvfp4GlimmerGateUpInputRows = 6656;

[[nodiscard]] std::size_t
nvfp4_glimmer_linear_swiglu_workspace_capacity_bytes(LinearPolicy policy, std::int32_t min_tokens,
                                                     std::int32_t max_tokens);

// `workspace` may be null up to 16 columns.
void nvfp4_glimmer_linear_swiglu_dispatch(const Tensor& x, const Weight& weight, Tensor& out,
                                          LinearPolicy policy, WorkspaceArena* workspace,
                                          cudaStream_t stream);

} // namespace ninfer::ops::detail
