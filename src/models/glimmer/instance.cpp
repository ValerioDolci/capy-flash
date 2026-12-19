#include "models/glimmer/instance.h"

#include "artifact/formats.h"
#include "artifact/reader.h"
#include "core/startup.h"
#include "models/glimmer/load.h"
#include "models/glimmer/program/program.h"

#include <algorithm>
#include <chrono>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::models::glimmer {
namespace {

using Clock = std::chrono::steady_clock;

// What this Program implements: up to kMaximumEngineConcurrency requests at a time, a device-only
// context cache at one request, BF16 KV, text only.
void validate_options(const EngineOptions& options, const ExecutionContext& execution) {
    if (options.tp != 1 && options.tp != 2) {
        throw std::invalid_argument("Glimmer runs on one or two GPUs: pass --tp 1 or --tp 2");
    }
    if (execution.tp != options.tp || !execution.dev[0]) {
        throw std::invalid_argument("Engine execution context does not match options.tp");
    }
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    // More than one request: the lanes share one pool of KV pages (--kv-capacity) and decode
    // together in one forward per step; the context cache keeps one lane's sequence and needs one
    // lane.
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumEngineConcurrency) {
        throw std::invalid_argument("Glimmer serves 1.." +
                                    std::to_string(kMaximumEngineConcurrency) +
                                    " requests at a time: pass --max-concurrency 1.." +
                                    std::to_string(kMaximumEngineConcurrency));
    }
    if (options.max_concurrency > 1 && options.context_cache.enabled) {
        throw std::invalid_argument("Glimmer with --max-concurrency above 1 has no context "
                                    "cache: pass --no-prefix-reuse");
    }
    // The context cache keeps the last sequence of the one lane on the device (endpoint and prompt
    // anchor); it has no Host or disk tier.
    if (!options.context_cache.disk_directory.empty()) {
        throw std::invalid_argument("Glimmer context cache has no disk tier: remove "
                                    "--disk-cache-dir");
    }
    // --spec dflash2: the artifact's DFlash2 drafter (component dflash2), 1..15 drafts per round;
    // --spec auto: the same drafter, or an ordinary step, chosen for every decode step.
    if (options.speculative.backend != SpeculativeBackend::None &&
        ((options.speculative.backend != SpeculativeBackend::DFlash2 &&
          options.speculative.backend != SpeculativeBackend::Auto) ||
         options.speculative.draft_tokens == 0 || options.speculative.draft_tokens > 15 ||
         options.speculative.proposal_head != ProposalHead::Full)) {
        throw std::invalid_argument(
            "Glimmer speculative decoding is --spec dflash2|auto --draft-tokens 1..15 (the "
            "artifact's drafter), without --lm-head-draft");
    }
    if (options.enable_vision) {
        throw std::invalid_argument("Glimmer serves text only: remove --vision");
    }
    if (options.loop_contrast.mode != LoopContrast::Off) {
        throw std::invalid_argument("Glimmer has no loop contrast: remove --loopcd");
    }
    if (options.kv_cache != KvCacheStorage::BFloat16) {
        throw std::invalid_argument("Glimmer keeps its KV cache in BF16: pass --kv-dtype bf16");
    }
}

// The artifact's own limits: the context the checkpoint declares (max_position_embeddings).
void validate_artifact(const EngineOptions& options, const Config& config) {
    if (options.max_context > config.text.max_position_embeddings) {
        throw std::invalid_argument("Glimmer max_context " + std::to_string(options.max_context) +
                                    " exceeds the model's max_position_embeddings " +
                                    std::to_string(config.text.max_position_embeddings) +
                                    ": lower --max-context");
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
    : model(std::move(source)), parameters(*model),
      peer_parameters(model->device_count() == 2
                          ? std::make_unique<const execution::Parameters>(*model, 1)
                          : nullptr),
      frontend(make_frontend(
          {.tokenizer_json         = model->resources().tokenizer_json,
           .tokenizer_config_json  = model->resources().tokenizer_config_json,
           .chat_template_jinja    = model->resources().chat_template_jinja,
           .generation_config_json = model->resources().generation_config_json},
          {.chat_template_path = options.chat_template_path, .max_context = options.max_context})),
      capacity(options.max_context) {}

ModelInstance::~ModelInstance() = default;

bool is_glimmer_artifact(const std::filesystem::path& path) noexcept {
    try {
        const artifact::Reader reader(path);
        return is_glimmer(reader.directory());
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
    const std::string signature = "glimmer-text";
    auto context_cost           = runtime::resolve_context_machine_cost(
        {.hardware_class = runtime::context_cost_hardware_class(
             device.props.name, device.props.major, device.props.minor),
                   .prefill_signature = signature},
        options.context_cost.preset_path);
    // An automatic prefill chunk (EngineOptions::prefill_chunk 0) is 1024 here.
    EngineOptions planned = options;
    if (planned.prefill_chunk == 0) {
        planned.prefill_chunk = runtime::kAutomaticPrefillChunks.back();
    }
    instance->prefill_chunk           = planned.prefill_chunk;
    instance->prefill_chunk_automatic = options.prefill_chunk == 0;
    auto planner = make_sequence_planner(instance->parameters, instance->peer_parameters.get(),
                                         execution, planned);
    const auto budgets = rank_free_bytes(execution);
    auto resolution    = runtime::resolve_kv_capacity_symmetric(options.kv_capacity,
                                                                planner.capacity_curve(), budgets);
    auto sequence      = std::move(planner).finalize(resolution.main_page_groups);
    if (sequence.device_reservation_bytes() != resolution.runtime_reservation_bytes ||
        sequence.kv_capacity() != resolution.resolved_tokens) {
        throw std::logic_error("resolved KV capacity does not match the finalized Program plan");
    }
    instance->kv_capacity_resolution = resolution;
    planning.complete();

    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    instance->program = create_program(instance->parameters, instance->peer_parameters.get(),
                                       std::move(sequence), execution, options.startup_observer);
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
    summary.chat_format       = ChatFormat::Glimmer;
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
    summary.tp_drafter         = instance->program->tp_transport().drafter;
    return {std::move(instance), std::move(summary), std::move(context_cost.model)};
}

} // namespace ninfer::models::glimmer
