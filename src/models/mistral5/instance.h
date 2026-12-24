#pragma once

#include "core/device.h"
#include "models/mistral5/execution/program_parameters.h"
#include "models/mistral5/model.h"
#include "models/mistral5/program/runtime_types.h"
#include "runtime/engine/engine_family.h"
#include "runtime/engine/kv_capacity.h"
#include "runtime/engine/model_startup.h"

#include <memory>

namespace ninfer::models::mistral5 {

// The Mistral 5 model instance the common Engine cores run (runtime::EngineCore,
// runtime::CausalScoreCore).
struct ModelInstance {
    using ModelContract = RuntimeTypes;

    std::unique_ptr<Model> model;
    const execution::ProgramParameters parameters;
    // Rank 1's Parameters of a two-device Model; null at tensor-parallel width 1.
    const std::unique_ptr<const execution::ProgramParameters> peer_parameters;
    Frontend frontend;
    runtime::KvCapacityResolution kv_capacity_resolution;
    std::uint32_t prefill_chunk  = 0;
    bool prefill_chunk_automatic = false;
    const std::uint32_t capacity;
    std::unique_ptr<Program> program;

    ModelInstance(std::unique_ptr<Model> model, const EngineOptions& options);
    ~ModelInstance();
    ModelInstance(const ModelInstance&)            = delete;
    ModelInstance& operator=(const ModelInstance&) = delete;
};

using ConstructedModel = runtime::ConstructedModel<ModelInstance>;

// Construction over every rank of `execution` from options normalized by
// runtime::normalize_engine_options; execution.tp equals options.tp.
[[nodiscard]] ConstructedModel construct_model(const EngineOptions& options,
                                               ExecutionContext& execution);

// The Engine of a Mistral 5 artifact (models/families.cpp).
[[nodiscard]] std::unique_ptr<runtime::EngineFamily> start_engine(const EngineOptions& options,
                                                                  ExecutionContext& execution);

} // namespace ninfer::models::mistral5
