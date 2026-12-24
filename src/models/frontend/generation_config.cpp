#include "models/frontend/generation_config.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::models {

SamplingPreset sampling_preset_from(std::string_view generation_config_json,
                                    const SamplingFallbacks& fallbacks) {
    nlohmann::json config;
    try {
        config = nlohmann::json::parse(generation_config_json);
    } catch (const nlohmann::json::exception& error) {
        throw std::invalid_argument(std::string("malformed generation_config.json: ") +
                                    error.what());
    }
    if (!config.is_object()) {
        throw std::invalid_argument("generation_config.json must be an object");
    }
    const auto number = [&](const char* key, double fallback) {
        if (!config.contains(key) || config[key].is_null()) { return fallback; }
        if (!config[key].is_number()) {
            throw std::invalid_argument(std::string("generation_config.json ") + key +
                                        " must be a number");
        }
        return config[key].get<double>();
    };
    const bool sample = config.value("do_sample", true);
    SamplingPreset preset;
    preset.temperature = sample ? static_cast<float>(number("temperature", 1.0)) : 0.0F;
    preset.top_p       = static_cast<float>(number("top_p", fallbacks.top_p));
    preset.top_k       = static_cast<std::int32_t>(number("top_k", fallbacks.top_k));
    preset.min_p       = static_cast<float>(number("min_p", 0.0));
    return preset;
}

} // namespace ninfer::models
