#pragma once

#include "core/device.h"
#include "models/inkling2/execution/parameters.h"
#include "models/inkling2/model.h"
#include "models/inkling2/program/runtime_types.h"
#include "models/lanes/instance.h"
#include "runtime/engine/engine_family.h"

#include <memory>

namespace ninfer::models::inkling2 {

using ModelInstance = lanes::ModelInstance<Model, RuntimeTypes>;

// The Engine of an Inkling 2 artifact (models/families.cpp).
[[nodiscard]] std::unique_ptr<runtime::EngineFamily> start_engine(const EngineOptions& options,
                                                                  ExecutionContext& execution);

} // namespace ninfer::models::inkling2
