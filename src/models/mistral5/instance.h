#pragma once

#include "core/device.h"
#include "models/mistral5/execution/program_parameters.h"
#include "models/mistral5/model.h"
#include "models/mistral5/program/runtime_types.h"
#include "runtime/engine/context_cache/context_cost.h"
#include "runtime/engine/kv_capacity.h"

#include <filesystem>
#include <memory>

namespace ninfer::models::mistral5 {

// The Mistral 5 model instance the common Engine cores run (runtime::EngineCore,
// runtime::CausalScoreCore): the same members as runtime::ModelInstance over this family's
// contract.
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

struct ConstructedModel {
    std::unique_ptr<ModelInstance> instance;
    LoadSummary load;
    runtime::ContextMachineCostModel context_cost;
};

// Whether `path` opens as an artifact whose Text component is Mistral 5 (config.h is_mistral5).
// False for anything else, including a path that does not open: the other family then reports it.
[[nodiscard]] bool is_mistral5_artifact(const std::filesystem::path& path) noexcept;

// Construction over every rank of `execution` from options normalized by
// runtime::normalize_engine_options; execution.tp equals options.tp.
[[nodiscard]] ConstructedModel construct_model(const EngineOptions& options,
                                               ExecutionContext& execution);

} // namespace ninfer::models::mistral5
