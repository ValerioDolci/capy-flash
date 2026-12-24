#pragma once

#include "ninfer/types.h"

#include <string_view>

namespace ninfer::models {

// What a value missing from generation_config.json stands for.
struct SamplingFallbacks {
    double top_p = 1.0;
    double top_k = 0.0;
};

// The sampling of a checkpoint's generation_config.json: do_sample, temperature, top_p, top_k and
// min_p. A missing temperature is 1 and a missing min_p 0.
[[nodiscard]] SamplingPreset sampling_preset_from(std::string_view generation_config_json,
                                                  const SamplingFallbacks& fallbacks);

} // namespace ninfer::models
