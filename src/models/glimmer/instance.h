#pragma once

#include "core/device.h"
#include "models/glimmer/execution/parameters.h"
#include "models/glimmer/model.h"
#include "models/glimmer/program/runtime_types.h"
#include "models/lanes/instance.h"
#include "runtime/engine/engine_family.h"

#include <memory>

namespace ninfer::models::glimmer {

using ModelInstance = lanes::ModelInstance<Model, RuntimeTypes>;

// The Engine of a Glimmer artifact (models/families.cpp).
[[nodiscard]] std::unique_ptr<runtime::EngineFamily> start_engine(const EngineOptions& options,
                                                                  ExecutionContext& execution);

} // namespace ninfer::models::glimmer
