#pragma once

// Two-device tensor-parallel (tp == 2) geometry of the Glimmer Text backbone.
//
// Rank r holds its half of the attention heads (16/1 of 32/2) with their gate rows, half of the
// FFN width and half of the padded output head (load/sharding.h); everything on the residual axis
// is replicated. A layer exchanges twice, the attention output's and the FFN down projection's
// partial sums (BF16 all-reduces), so both ranks keep the same residual bit for bit.

#include "models/glimmer/config.h"

namespace ninfer::models::glimmer::execution {

inline constexpr int kTensorParallelWidth = 2;

// The logical Text config narrowed to one rank's share: query and KV heads, the FFN width and the
// padded output head rows are divided by `width`; the hidden size, head dimension, vocabulary,
// layer kinds and every constant are unchanged. Throws std::invalid_argument for an extent
// `width` does not divide.
[[nodiscard]] TextConfig shard_text_config(const TextConfig& config, int width);

} // namespace ninfer::models::glimmer::execution
