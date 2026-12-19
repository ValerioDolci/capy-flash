#include "models/mistral5/instance.h"

#include "artifact/formats.h"
#include "artifact/reader.h"
#include "core/startup.h"
#include "models/load_options.h"
#include "models/mistral5/config.h"
#include "models/mistral5/load.h"
#include "models/mistral5/program/program.h"
#include "models/mistral5/program/prompt_types.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::mistral5 {
namespace {

using Clock = std::chrono::steady_clock;

// What this Program implements: one or two GPUs, up to kMaximumConcurrency requests at a time,
// the MTP layer as the only speculative backend (one module, up to its depth of drafts per
// round), no images.
void validate_options(const EngineOptions& options, const ExecutionContext& execution) {
    if (options.tp != 1 && options.tp != 2) {
        throw std::invalid_argument("Mistral 5 runs on one or two GPUs: pass --tp 1 or --tp 2");
    }
    if (execution.tp != options.tp || !execution.dev[0]) {
        throw std::invalid_argument("Engine execution context does not match options.tp");
    }
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Mistral 5 serves 1.." + std::to_string(kMaximumConcurrency) +
                                    " requests at a time: pass --max-concurrency 1.." +
                                    std::to_string(kMaximumConcurrency));
    }
    if (options.enable_vision) {
        throw std::invalid_argument("Mistral 5 has no vision component: remove --vision");
    }
    if (options.speculative.backend != SpeculativeBackend::None &&
        (options.speculative.backend != SpeculativeBackend::Mtp ||
         options.speculative.proposal_head != ProposalHead::Full)) {
        throw std::invalid_argument(
            "Mistral 5 speculative decoding is --spec mtp (the artifact's MTP layer), without "
            "--lm-head-draft");
    }
}

// The artifact's own limits: the context the checkpoint declares and the MTP depth.
void validate_artifact(const EngineOptions& options, const Config& config) {
    if (options.max_context > config.text.max_position_embeddings) {
        throw std::invalid_argument("Mistral 5 max_context " + std::to_string(options.max_context) +
                                    " exceeds the model's " +
                                    std::to_string(config.text.max_position_embeddings) +
                                    " positions: lower --max-context");
    }
    if (options.speculative.backend == SpeculativeBackend::Mtp) {
        if (!config.mtp) {
            throw std::invalid_argument(
                "--spec mtp needs the artifact's mtp component (convert with --components "
                "text,mtp)");
        }
        if (options.speculative.draft_tokens == 0 ||
            options.speculative.draft_tokens > config.text.mtp_depth) {
            throw std::invalid_argument("Mistral 5 MTP drafts 1.." +
                                        std::to_string(config.text.mtp_depth) +
                                        " tokens per round: pass --draft-tokens 1.." +
                                        std::to_string(config.text.mtp_depth));
        }
    }
}

std::size_t free_device_bytes(int device) {
    int previous = 0;
    CUDA_CHECK(cudaGetDevice(&previous));
    CUDA_CHECK(cudaSetDevice(device));
    std::size_t free_bytes   = 0;
    std::size_t total_bytes  = 0;
    const cudaError_t status = cudaMemGetInfo(&free_bytes, &total_bytes);
    CUDA_CHECK(cudaSetDevice(previous));
    CUDA_CHECK(status);
    return free_bytes;
}

std::vector<std::size_t> rank_free_bytes(const ExecutionContext& execution) {
    std::vector<std::size_t> out;
    for (int rank = 0; rank < execution.tp; ++rank) {
        out.push_back(free_device_bytes(execution.dev[static_cast<std::size_t>(rank)]->device));
    }
    return out;
}

void synchronize_ranks(const ExecutionContext& execution) {
    for (int rank = 0; rank < execution.tp; ++rank) {
        execution.dev[static_cast<std::size_t>(rank)]->synchronize();
    }
}

} // namespace

ModelInstance::ModelInstance(std::unique_ptr<Model> source, const EngineOptions& options)
    : model(std::move(source)), parameters(*model, 0, options.lossy_weights.m5_gdp_q8),
      peer_parameters(model->device_count() == 2
                          ? std::make_unique<const execution::ProgramParameters>(
                                *model, 1, options.lossy_weights.m5_gdp_q8)
                          : nullptr),
      frontend(make_model_frontend(model->resources(), options)), capacity(options.max_context) {}

ModelInstance::~ModelInstance() = default;

bool is_mistral5_artifact(const std::filesystem::path& path) noexcept {
    try {
        const artifact::Reader reader(path);
        return is_mistral5(reader.directory());
    } catch (...) { return false; }
}

ConstructedModel construct_model(const EngineOptions& options, ExecutionContext& execution) {
    validate_options(options, execution);
    DeviceContext& device = execution.primary();
    const auto start      = Clock::now();
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    artifact::Reader reader(options.artifact_path);
    inspect.complete();
    StartupPhaseScope binding(options.startup_observer, StartupPhase::TargetPlan);
    validate_artifact(options, parse_config(reader.directory(), models::load_options(options)));
    auto plan = plan_load(reader, models::load_options(options));
    // Active KV in RAM: the Host KV planes count in the page-locked limit before the weights.
    plan.reserve_host_pinned_bytes(active_kv_host_pinned_bytes(plan.config(), options));
    binding.complete();
    auto model = materialize_model(std::move(plan), execution, &options.startup_observer);
    synchronize_ranks(execution);
    StartupPhaseScope frontend(options.startup_observer, StartupPhase::FrontendInitialize);
    auto instance = std::make_unique<ModelInstance>(std::move(model), options);
    if ((execution.tp == 2) != (instance->peer_parameters != nullptr)) {
        throw std::logic_error("loaded Model device count does not match the Engine tp");
    }
    frontend.complete();

    StartupPhaseScope planning(options.startup_observer, StartupPhase::TargetFinalize);
    const std::string signature = "mistral5-text";
    auto context_cost           = runtime::resolve_context_machine_cost(
        {.hardware_class = runtime::context_cost_hardware_class(
             device.props.name, device.props.major, device.props.minor),
                   .prefill_signature = signature},
        options.context_cost.preset_path);
    // An automatic prefill chunk (EngineOptions::prefill_chunk 0) is the largest automatic one.
    EngineOptions planned = options;
    if (planned.prefill_chunk == 0) {
        planned.prefill_chunk = runtime::kAutomaticPrefillChunks.back();
    }
    instance->prefill_chunk           = planned.prefill_chunk;
    instance->prefill_chunk_automatic = options.prefill_chunk == 0;
    auto planner                      = instance->peer_parameters != nullptr
                                            ? make_sequence_planner(instance->parameters, *instance->peer_parameters,
                                                                    device, planned)
                                            : make_sequence_planner(instance->parameters, device, planned);
    const auto budgets                = rank_free_bytes(execution);
    // The offloaded experts take the device memory the KV leaves: an automatic KV capacity becomes
    // max_context tokens per request.
    KvCapacityPolicy kv_policy = options.kv_capacity;
    if (options.routed_experts.backend == RoutedExpertBackend::Offload &&
        kv_policy.mode == KvCapacityMode::Automatic) {
        kv_policy =
            KvCapacityPolicy::explicit_capacity(options.max_context * options.max_concurrency);
    }
    auto resolution =
        runtime::resolve_kv_capacity_symmetric(kv_policy, planner.capacity_curve(), budgets);
    auto sequence = std::move(planner).finalize(resolution.main_page_groups);
    if (sequence.device_reservation_bytes() != resolution.runtime_reservation_bytes ||
        sequence.kv_capacity() != resolution.resolved_tokens) {
        throw std::logic_error("resolved KV capacity does not match the finalized Program plan");
    }
    instance->kv_capacity_resolution = resolution;
    planning.complete();

    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    instance->program =
        instance->peer_parameters != nullptr
            ? create_program(instance->parameters, *instance->peer_parameters, std::move(sequence),
                             execution, options.startup_observer)
            : create_program(instance->parameters, std::move(sequence), device,
                             options.startup_observer);
    synchronize_ranks(execution);
    program.complete();
    const auto after = rank_free_bytes(execution);
    instance->kv_capacity_resolution.available_after_startup_bytes =
        *std::min_element(after.begin(), after.end());

    const auto& stats = instance->model->storage_stats();
    LoadSummary summary;
    summary.architecture      = std::string(kTextArchitecture);
    summary.turn_anchors      = 0;
    summary.model_name        = instance->model->info().name;
    summary.chat_format       = model_chat_format();
    summary.prefill_signature = signature;
    std::set<std::string> formats;
    const auto& loaded = *instance->model;
    for (int rank = 0; rank < loaded.device_count(); ++rank) {
        for (const auto& weight : loaded.weight_data(rank)) {
            for (const auto& part : weight.view.parts) {
                formats.emplace(artifact::format_name(part.parent->geometry.format));
            }
        }
    }
    summary.weight_formats.assign(formats.begin(), formats.end());
    summary.load_seconds             = std::chrono::duration<double>(Clock::now() - start).count();
    summary.upload_seconds           = stats.upload_seconds;
    summary.artifact_bytes_read      = stats.read_bytes;
    summary.host_to_device_bytes     = stats.h2d_bytes;
    summary.peak_staging_bytes       = stats.peak_staging_bytes;
    summary.device_object_count      = stats.device_object_count;
    summary.host_object_count        = stats.host_object_count;
    summary.host_mapped_bytes        = stats.host_mapped_bytes;
    summary.host_pageable_bytes      = stats.host_pageable_bytes;
    summary.host_pageable_objects    = stats.host_pageable_objects;
    summary.host_mapped_objects      = stats.host_mapped_objects;
    summary.host_pinned_limit_bytes  = stats.host_pinned_limit_bytes;
    summary.host_pinned_alloc_failed = stats.host_pinned_alloc_failed;
    for (int i = 0; i < stats.device_count; ++i) {
        const auto rank = static_cast<std::size_t>(i);
        summary.devices.push_back({.device               = execution.dev[rank]->device,
                                   .capacity_bytes       = stats.per_device_capacity_bytes[rank],
                                   .host_to_device_bytes = stats.per_device_h2d_bytes[rank],
                                   .sharded_bytes        = stats.sharded_bytes[rank],
                                   .replicated_bytes     = stats.replicated_bytes[rank],
                                   .local_bytes          = stats.local_bytes[rank],
                                   .host_mapped_bytes = stats.per_device_host_mapped_bytes[rank]});
    }
    summary.context_cost       = std::move(context_cost.summary);
    summary.tp_transport       = instance->program->tp_transport().transport;
    summary.tp_eager_transport = instance->program->tp_transport().eager_transport;
    return {std::move(instance), std::move(summary), std::move(context_cost.model)};
}

} // namespace ninfer::models::mistral5
