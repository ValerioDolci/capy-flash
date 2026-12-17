#pragma once

#include "ninfer/types.h"

#include <cstdint>

namespace ninfer::models::vision {

// Checks the Engine's Vision options for every family with a Vision tower: live media memory with
// Vision, the options that need Vision, the encoding device among the ranks' devices, the item
// and prompt merged-token ceilings, and the media preparation threads. `default_max_vision_tokens`
// is the family's item ceiling without max_vision_tokens, which the prompt ceiling must hold.
// Throws std::invalid_argument naming the option.
void validate_engine_options(const EngineOptions& options, std::uint32_t default_max_vision_tokens);

} // namespace ninfer::models::vision
