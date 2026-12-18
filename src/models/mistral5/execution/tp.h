#pragma once

// Two-device tensor-parallel (tp == 2) geometry of the Mistral 5 Text backbone
// (load/sharding.h): rank r holds half of the GDP heads, of the attention query heads, of the
// shared-expert and dense-FFN intermediate and of the output head's vocabulary rows; the wide
// residual, the K/V head, the indexer, the router and the latent projections are replicated.
// A block exchanges the mixer's row-parallel output (BF16, X0), the routed experts' FP32 partial
// (X1) and the shared expert's or dense FFN's row-parallel output (BF16, X2).

#include "models/mistral5/config.h"

namespace ninfer::models::mistral5::execution {

inline constexpr int kTensorParallelWidth = 2;

// The logical Text config narrowed to one rank's share: GDP heads, query heads, dense and shared
// intermediate divided by `width`; hidden size, KV head, indexer, experts, blocks and every
// constant unchanged. Throws std::invalid_argument for an extent `width` does not divide.
[[nodiscard]] TextConfig shard_text_config(const TextConfig& config, int width);

} // namespace ninfer::models::mistral5::execution
