#pragma once

#include "models/glimmer/config.h"
#include "models/lora/lora.h"
#include "ninfer/types.h"

namespace ninfer::models::glimmer::loading {

using lora::Lora;
// One layer's operands: attention_input, attention_output, ffn_input, ffn_down
// (execution::LayerParameters).
using lora::LoraLayer;
using lora::LoraMatrix;

// Reads and checks the whole adapter against the model and shards it for `tp` ranks. Throws
// std::invalid_argument "--lora: <file>: ..." for anything the engine would not apply exactly.
[[nodiscard]] Lora load_lora(const LoraOptions& options, const TextConfig& config, int tp);

} // namespace ninfer::models::glimmer::loading
