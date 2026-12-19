#include "runtime/contract/sampling.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::runtime {
namespace {

[[noreturn]] void invalid(std::string message, std::string field) {
    throw RequestError(RequestErrorKind::InvalidSampling, std::move(message), std::move(field));
}

void validate(const ResolvedSamplingParameters& sampling) {
    if (!std::isfinite(sampling.temperature) || !std::isfinite(sampling.top_p) ||
        !std::isfinite(sampling.min_p) || !std::isfinite(sampling.presence_penalty) ||
        !std::isfinite(sampling.frequency_penalty)) {
        invalid("sampling parameters must be finite", "sampling");
    }
    if (sampling.temperature < 0.0F || sampling.temperature > 2.0F) {
        invalid("temperature must be in [0,2]", "temperature");
    }
    if (sampling.top_p < 0.0F || sampling.top_p > 1.0F) {
        invalid("top_p must be in [0,1]", "top_p");
    }
    if (sampling.min_p < 0.0F || sampling.min_p > 1.0F) {
        invalid("min_p must be in [0,1]", "min_p");
    }
    if (sampling.presence_penalty < -2.0F || sampling.presence_penalty > 2.0F) {
        invalid("presence_penalty must be in [-2,2]", "presence_penalty");
    }
    if (sampling.frequency_penalty < -2.0F || sampling.frequency_penalty > 2.0F) {
        invalid("frequency_penalty must be in [-2,2]", "frequency_penalty");
    }
}

} // namespace

ResolvedSamplingParameters resolve_sampling(const ModelSamplingDefaults& defaults,
                                            SamplingMode mode, const SamplingOverrides& overrides) {
    if (defaults.top_k_cap < 1) { throw std::invalid_argument("model top_k cap must be positive"); }
    const SamplingPreset& preset = defaults.for_mode(mode);
    // The model declares the exact candidate domain of its sampler: a top_k in [0,cap], where
    // zero means the cap; runtimes see only concrete values inside it.
    const std::int32_t top_k = overrides.top_k.value_or(preset.top_k);
    if (top_k < 0 || top_k > defaults.top_k_cap) {
        invalid("top_k must be in [0," + std::to_string(defaults.top_k_cap) + "]", "top_k");
    }
    ResolvedSamplingParameters resolved{
        .temperature       = overrides.temperature.value_or(preset.temperature),
        .top_k             = top_k == 0 ? defaults.top_k_cap : top_k,
        .top_p             = overrides.top_p.value_or(preset.top_p),
        .min_p             = overrides.min_p.value_or(preset.min_p),
        .presence_penalty  = overrides.presence_penalty.value_or(preset.presence_penalty),
        .frequency_penalty = overrides.frequency_penalty.value_or(preset.frequency_penalty),
        .seed              = overrides.seed.value_or(0),
    };
    validate(resolved);
    return resolved;
}

} // namespace ninfer::runtime
