#pragma once

#include "core/device.h"
#include "ninfer/types.h"

#include <string_view>

namespace ninfer::models::lanes {

// Throws std::invalid_argument on the options no lane Program serves: another width than one or two
// GPUs, more than kMaximumEngineConcurrency requests, a disk tier of the context cache, a KV cache
// other than BF16. `model` names the model in the messages.
void validate_engine_options(const EngineOptions& options, const ExecutionContext& execution,
                             std::string_view model);

} // namespace ninfer::models::lanes
