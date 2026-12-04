#pragma once

#include "core/weight.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/linear.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

[[nodiscard]] std::size_t fp8_linear_workspace_capacity_bytes(std::int32_t output_rows,
                                                              std::int32_t input_rows,
                                                              LinearPolicy policy,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens);

void fp8_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                  WorkspaceArena* workspace, cudaStream_t stream);

// A Qwen4Exp draft proposal head row block (models/qwen3_5/execution/qwen4_draft_head.h): rows of
// the K = 5120 output head held as a view or as copied rows, so its planes are not one stored
// payload (payload_bytes 0), at a row count below the full head that the shape registry does not
// name. fp8_dispatch runs it at T = 1 on a GEMV in whole 16-row tiles, A16 at every policy; the
// registry (fp8_linear_workspace_capacity_bytes) keeps refusing every shape it does not name, so
// only the layout admits these rows.
[[nodiscard]] bool fp8_draft_row_block(const Weight& weight) noexcept;
// The workspace of a draft row block at `tokens` columns: none at T = 1; any other T is refused.
[[nodiscard]] std::size_t fp8_draft_row_block_workspace_bytes(std::int32_t tokens);

} // namespace ninfer::ops::detail
