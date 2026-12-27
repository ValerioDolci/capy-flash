#pragma once

// Members of a component's config.json as the families' parsers read them. Every error is an
// ArtifactError that names the member.

#include "artifact/schema.h"

#include <cstdint>
#include <string>

namespace ninfer::models {

// A positive integer of the Tensor's i32 domain.
[[nodiscard]] std::uint32_t dimension(const artifact::Json& config, const char* name);

// A positive finite FP32: the value called `label`, or the config's member `name`.
[[nodiscard]] float positive_float(const artifact::Json& value, const std::string& label);
[[nodiscard]] float positive_float(const artifact::Json& config, const char* name);

// A member the reference reads and the implementation supports at one value only; absent, it has
// that value.
void fixed(const artifact::Json& config, const char* name, const artifact::Json& expected);

} // namespace ninfer::models
