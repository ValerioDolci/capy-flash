#pragma once

#include "core/device.h"
#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/model.h"
#include "models/qwen3_5/program/runtime_types.h"
#include "runtime/engine/engine_family.h"
#include "runtime/engine/kv_capacity.h"
#include "runtime/engine/model_startup.h"

#include <cstdint>
#include <memory>

namespace ninfer::models::qwen3_5 {

// The Qwen model instance the common Engine cores run (runtime::EngineCore,
// runtime::CausalScoreCore).
struct ModelInstance {
    using ModelContract = RuntimeTypes;

    std::unique_ptr<Model> model;
    const execution::Parameters parameters;
    // Rank 1's Parameters of a two-device Model; null at tensor-parallel width 1.
    const std::unique_ptr<const execution::Parameters> peer_parameters;
    Frontend frontend;
    runtime::KvCapacityResolution kv_capacity_resolution;
    // The prefill chunk the Program was planned with and whether the Engine chose it
    // (EngineOptions::prefill_chunk 0): MemorySummary::base_prefill_chunk.
    std::uint32_t prefill_chunk  = 0;
    bool prefill_chunk_automatic = false;
    const std::uint32_t capacity;
    std::unique_ptr<Program> program;

    ModelInstance(std::unique_ptr<Model> model, const EngineOptions& options,
                  const lora::Lora* lora = nullptr);
    ~ModelInstance();
    ModelInstance(const ModelInstance&)            = delete;
    ModelInstance& operator=(const ModelInstance&) = delete;
};

using ConstructedModel = runtime::ConstructedModel<ModelInstance>;

// Construction over every rank of `ranks` from options normalized by
// runtime::normalize_engine_options; ranks.tp equals options.tp and rank r runs on ranks.dev[r].
[[nodiscard]] ConstructedModel construct_model(const EngineOptions& options,
                                               ExecutionContext& ranks);

// The Engine of a Qwen artifact (models/families.cpp).
[[nodiscard]] std::unique_ptr<runtime::EngineFamily> start_engine(const EngineOptions& options,
                                                                  ExecutionContext& execution);

} // namespace ninfer::models::qwen3_5
