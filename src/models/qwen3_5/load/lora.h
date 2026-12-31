#pragma once

#include "models/lora/lora.h"
#include "models/qwen3_5/config.h"

namespace ninfer::models::qwen3_5::loading {

// The operands of a Qwen4Exp layer in lora::Lora: the attention or GDN mixer's input and output,
// the GDN control (empty on an attention layer), and the shared expert's gate|up and down.
enum LoraOperand : std::size_t {
    kLoraMixerInput,
    kLoraMixerOutput,
    kLoraGdnControl,
    kLoraSharedGateUp,
    kLoraSharedDown,
    kLoraOperands
};

// lora::load_lora() for Qwen4 35B-A3B (docs/maintainer/qwen4-lora.md). Throws std::invalid_argument
// for any other model of the family: for Flash-Next because the file's geometry is not its own.
[[nodiscard]] lora::Lora load_lora(const LoraOptions& options, const Config& config, int tp);

// Throws std::invalid_argument for a setting of a Qwen4 run that an adapter does not support.
void validate_lora_options(const EngineOptions& options);

} // namespace ninfer::models::qwen3_5::loading
