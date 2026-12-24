#pragma once

// The model instance of a lane family and its construction from an artifact.

#include "artifact/reader.h"
#include "core/device.h"
#include "core/startup.h"
#include "models/frontend/chat_frontend.h"
#include "models/lanes/state_images.h"
#include "ninfer/types.h"
#include "runtime/engine/context_cache/context_cost.h"
#include "runtime/engine/kv_capacity.h"
#include "runtime/engine/model_startup.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::lanes {

// The model instance the common Engine cores run (runtime::EngineCore, runtime::CausalScoreCore).
// Runtime is the family's RuntimeTypes: its Program contract (program.h) and its Frontend.
template <class LoadedModel, class Runtime>
struct ModelInstance {
    using ModelContract = Runtime;
    using Model         = LoadedModel;
    using Parameters    = typename Runtime::Parameters;

    std::unique_ptr<Model> model;
    const Parameters parameters;
    // Rank 1's Parameters of a two-device Model; null at tensor-parallel width 1.
    const std::unique_ptr<const Parameters> peer_parameters;
    typename Runtime::Frontend frontend;
    runtime::KvCapacityResolution kv_capacity_resolution;
    std::uint32_t prefill_chunk  = 0;
    bool prefill_chunk_automatic = false;
    const std::uint32_t capacity;
    std::unique_ptr<typename Runtime::Program> program;

    // `adapter` (none, or the family's one pointer) goes to every rank's Parameters.
    template <class... Adapter>
    ModelInstance(std::unique_ptr<Model> source, const ChatFrontendResources& resources,
                  const EngineOptions& options, const Adapter*... adapter)
        : model(std::move(source)), parameters(*model, 0, adapter...),
          peer_parameters(model->device_count() == 2
                              ? std::make_unique<const Parameters>(*model, 1, adapter...)
                              : nullptr),
          frontend(Runtime::Frontend::load(resources, chat_frontend_options(options))),
          capacity(options.max_context) {}

    ModelInstance(const ModelInstance&)            = delete;
    ModelInstance& operator=(const ModelInstance&) = delete;
};

// Loads the artifact, plans the lanes over the free memory and creates the Program, over every rank
// of `execution`, from options normalized by runtime::normalize_engine_options; execution.tp equals
// options.tp. Startup is the family's part:
//   Instance             its ModelInstance
//   kSignature           LoadSummary::prefill_signature, the key of the measured prefill costs
//   kHintsKvCapacity     a refused --kv-capacity says what fits (runtime::kv_capacity_hint)
//   validate(options, execution)       the options the family does not serve
//   plan(reader, options)              the artifact's load plan, after the artifact's own limits
//   adapter(reader, options)           optional: the family's std::optional adapter, read before
//   the
//                                      weights and passed to every rank's Parameters
//   describe_adapter(adapter, options, summary)   with adapter(): its LoadSummary fields
//   materialize(plan, execution, observer)
//   frontend_resources(model)
//   describe(instance, summary)        the LoadSummary fields that are the family's: architecture,
//                                      chat_format, reasoning_efforts, weight_formats, tp_drafter
template <class Startup>
[[nodiscard]] runtime::ConstructedModel<typename Startup::Instance>
construct_model(const EngineOptions& options, ExecutionContext& execution) {
    using Instance         = typename Startup::Instance;
    using Contract         = typename Instance::ModelContract;
    constexpr bool kAdapts = requires(const artifact::Reader& r) { Startup::adapter(r, options); };
    Startup::validate(options, execution);
    const auto start = std::chrono::steady_clock::now();
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    artifact::Reader reader(options.artifact_path);
    inspect.complete();
    StartupPhaseScope binding(options.startup_observer, StartupPhase::TargetPlan);
    auto plan          = Startup::plan(reader, options);
    const auto adapter = [&] {
        if constexpr (kAdapts) {
            return Startup::adapter(reader, options);
        } else {
            return nullptr;
        }
    }();
    binding.complete();
    auto model = Startup::materialize(std::move(plan), execution, &options.startup_observer);
    runtime::synchronize_ranks(execution);
    StartupPhaseScope frontend(options.startup_observer, StartupPhase::FrontendInitialize);
    const ChatFrontendResources resources = Startup::frontend_resources(*model);
    auto instance                         = [&] {
        if constexpr (kAdapts) {
            return std::make_unique<Instance>(std::move(model), resources, options,
                                              adapter ? &*adapter : nullptr);
        } else {
            return std::make_unique<Instance>(std::move(model), resources, options);
        }
    }();
    if ((execution.tp == 2) != (instance->peer_parameters != nullptr)) {
        throw std::logic_error("loaded Model device count does not match the Engine tp");
    }
    frontend.complete();

    StartupPhaseScope planning(options.startup_observer, StartupPhase::TargetFinalize);
    const std::string signature = Startup::kSignature;
    auto context_cost = runtime::primary_context_machine_cost(execution, options, signature);
    // An automatic prefill chunk (EngineOptions::prefill_chunk 0) is 1024 here.
    EngineOptions planned = options;
    if (planned.prefill_chunk == 0) {
        planned.prefill_chunk = runtime::kAutomaticPrefillChunks.back();
    }
    instance->prefill_chunk           = planned.prefill_chunk;
    instance->prefill_chunk_automatic = options.prefill_chunk == 0;
    const auto planner_of             = [&](const EngineOptions& candidate) {
        return Contract::make_sequence_planner(
            instance->parameters, instance->peer_parameters.get(), execution, candidate);
    };
    auto planner               = planner_of(planned);
    const auto budgets         = runtime::rank_free_bytes(execution);
    const ContextMemory memory = [&] {
        try {
            return resolve_context_memory(options.kv_capacity, planner.capacity_curve(), budgets,
                                          planner.state_image_bytes(),
                                          options.context_cache.device_state_slots.value_or(0U));
        } catch (const std::invalid_argument& error) {
            if (!Startup::kHintsKvCapacity) { throw; }
            // The refusal names what fits; requests are not shrunk silently.
            const auto fits = [&](const KvCapacityPolicy& kv_capacity, std::uint32_t lanes,
                                  std::uint32_t context) {
                EngineOptions candidate   = planned;
                candidate.kv_capacity     = kv_capacity;
                candidate.max_concurrency = lanes;
                candidate.max_context     = context;
                (void)runtime::resolve_kv_capacity_symmetric(
                    kv_capacity, planner_of(candidate).capacity_curve(), budgets);
            };
            throw std::invalid_argument(
                error.what() +
                runtime::kv_capacity_hint(options.kv_capacity, planner.capacity_curve(), budgets,
                                          options.max_concurrency, options.max_context, fits));
        }
    }();
    auto sequence = std::move(planner).finalize(memory.pool.main_page_groups, memory.images);
    if (sequence.device_reservation_bytes() != memory.pool.runtime_reservation_bytes ||
        sequence.kv_capacity() != memory.pool.resolved_tokens) {
        throw std::logic_error("resolved KV capacity does not match the finalized Program plan");
    }
    instance->kv_capacity_resolution = memory.pool;
    planning.complete();

    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    instance->program = Contract::create_program(
        instance->parameters, instance->peer_parameters.get(), std::move(sequence), execution);
    runtime::synchronize_ranks(execution);
    program.complete();
    instance->kv_capacity_resolution.available_after_startup_bytes =
        std::ranges::min(runtime::rank_free_bytes(execution));

    LoadSummary summary =
        runtime::storage_summary(instance->model->storage_stats(), execution, start);
    summary.turn_anchors       = 0;
    summary.model_name         = instance->model->info().name;
    summary.prefill_signature  = signature;
    summary.context_cost       = std::move(context_cost.summary);
    summary.tp_transport       = instance->program->tp_transport().transport;
    summary.tp_eager_transport = instance->program->tp_transport().eager_transport;
    Startup::describe(*instance, summary);
    if constexpr (kAdapts) {
        if (adapter) { Startup::describe_adapter(*adapter, options, summary); }
    }
    return {std::move(instance), std::move(summary), std::move(context_cost.model)};
}

} // namespace ninfer::models::lanes
