#pragma once

#include "ninfer/types.h"

namespace ninfer::runtime {

// The options every model family receives: the purpose's fixed values, one device per
// tensor-parallel rank, and the context cache's capacities resolved. Throws std::invalid_argument
// on what no family accepts.
[[nodiscard]] EngineOptions normalize_engine_options(EngineOptions options);

} // namespace ninfer::runtime
