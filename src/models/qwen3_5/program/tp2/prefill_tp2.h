#pragma once

// The two-device (tp 2) output head of a prompt's prefill (prefill_tp2.cpp).

#include "core/tensor.h"
#include "models/qwen3_5/program/context.h"

namespace ninfer::models::qwen3_5::execution {

// The vocabulary-split output head over one retained hidden column into rank 0's `logits`.
void project_split_output_head(PrefillContext& state, const Tensor& hidden, Tensor& logits);

} // namespace ninfer::models::qwen3_5::execution
