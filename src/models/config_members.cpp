#include "models/config_members.h"

#include <cmath>
#include <limits>

namespace ninfer::models {

using artifact::ArtifactError;
using artifact::Json;

std::uint32_t dimension(const Json& config, const char* name) {
    const auto n = artifact::require_u64(config.at(name), name, true);
    if (n > std::numeric_limits<std::int32_t>::max()) {
        throw ArtifactError(std::string(name) + ": config dimension exceeds i32");
    }
    return static_cast<std::uint32_t>(n);
}

float positive_float(const Json& value, const std::string& label) {
    if (!value.is_number()) { throw ArtifactError(label + " must be a real value"); }
    const float result = value.get<float>();
    if (!std::isfinite(result) || result <= 0) {
        throw ArtifactError(label + " must be positive finite FP32");
    }
    return result;
}

float positive_float(const Json& config, const char* name) {
    return positive_float(config.at(name), std::string(name));
}

void fixed(const Json& config, const char* name, const Json& expected) {
    if (config.contains(name) && config.at(name) != expected) {
        throw ArtifactError(std::string(name) + ": supported value is " + expected.dump());
    }
}

} // namespace ninfer::models
