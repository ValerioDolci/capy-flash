#include "models/mistral5/instance.h"

#include "artifact/reader.h"
#include "core/startup.h"
#include "models/load_options.h"
#include "models/mistral5/config.h"
#include "models/mistral5/load.h"
#include "models/mistral5/program/program.h"
#include "models/mistral5/program/prompt_types.h"
#include "models/mistral5/chat_format.h"
#include "models/vision/engine_options.h"
#include "runtime/engine/family_engine.h"

#include <algorithm>
#include <chrono>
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
    if (!options.masked_scripts.empty() || options.loop_contrast.mode != LoopContrast::Off) {
        throw std::invalid_argument(
            "masked scripts and loop contrast are not supported on Mistral 5");
    }
    if (!options.chat_template_path.empty()) {
        throw std::invalid_argument("Mistral 5 builds its prompts from its own chat format, not "
                                    "from a Jinja template: drop --chat-template");
    }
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
    vision::validate_engine_options(options, kDefaultMaxVisionTokens);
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
    const std::uint32_t exclusive = options.routed_experts.exclusive_layers.value_or(0);
    if (exclusive > 0 && options.routed_experts.backend != RoutedExpertBackend::Offload) {
        throw std::invalid_argument("--expert-exclusive-layers needs --experts offload");
    }
    if (options.routed_experts.host_layers > 0) {
        throw std::invalid_argument("--expert-host-layers is for Qwen4-35B-A3B: --experts offload "
                                    "keeps this model's experts in RAM");
    }
    if (exclusive > config.text.count(Ffn::Moe)) {
        throw std::invalid_argument(
            "--expert-exclusive-layers " + std::to_string(exclusive) + ": the model has " +
            std::to_string(config.text.count(Ffn::Moe)) + " Text layers with routed experts");
    }
}

} // namespace

ModelInstance::ModelInstance(std::unique_ptr<Model> source, const EngineOptions& options)
    : model(std::move(source)), parameters(*model, 0),
      peer_parameters(model->device_count() == 2
                          ? std::make_unique<const execution::ProgramParameters>(*model, 1)
                          : nullptr),
      frontend(make_model_frontend(model->resources(), options)), capacity(options.max_context) {}

ModelInstance::~ModelInstance() = default;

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
    runtime::synchronize_ranks(execution);
    StartupPhaseScope frontend(options.startup_observer, StartupPhase::FrontendInitialize);
    auto instance = std::make_unique<ModelInstance>(std::move(model), options);
    if ((execution.tp == 2) != (instance->peer_parameters != nullptr)) {
        throw std::logic_error("loaded Model device count does not match the Engine tp");
    }
    frontend.complete();

    StartupPhaseScope planning(options.startup_observer, StartupPhase::TargetFinalize);
    const std::string signature = "mistral5-text";
    auto context_cost = runtime::primary_context_machine_cost(execution, options, signature);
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
    const auto budgets                = runtime::rank_free_bytes(execution);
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
    if (options.speculative.prompt_lookup) {
        instance->program->install_number_tokens(instance->frontend.number_tokens());
    }
    runtime::synchronize_ranks(execution);
    // The device expert layers are on the GPUs since the Program was built: nothing reads their
    // banks any more.
    const std::uint64_t host_released = device_expert_layers(instance->model->options()) > 0
                                            ? instance->model->release_pageable_host_weights()
                                            : 0;
    program.complete();
    const auto after = runtime::rank_free_bytes(execution);
    instance->kv_capacity_resolution.available_after_startup_bytes =
        *std::min_element(after.begin(), after.end());

    const auto& loaded        = *instance->model;
    LoadSummary summary       = runtime::storage_summary(loaded.storage_stats(), execution, start);
    summary.architecture      = std::string(kTextArchitecture);
    summary.turn_anchors      = 0;
    summary.model_name        = loaded.info().name;
    summary.chat_format       = kChatFormat;
    summary.reasoning_efforts = kReasoningEfforts;
    summary.prefill_signature = signature;
    const auto formats        = runtime::resident_weight_formats(loaded);
    summary.weight_formats.assign(formats.begin(), formats.end());
    summary.host_released_bytes = host_released;
    summary.host_released_mapped_bytes =
        host_released != 0 ? loaded.storage_stats().host_pageable_mapped_bytes : 0;
    summary.context_cost       = std::move(context_cost.summary);
    summary.tp_transport       = instance->program->tp_transport().transport;
    summary.tp_eager_transport = instance->program->tp_transport().eager_transport;
    return {std::move(instance), std::move(summary), std::move(context_cost.model)};
}

std::unique_ptr<runtime::EngineFamily> start_engine(const EngineOptions& options,
                                                    ExecutionContext& execution) {
    return std::make_unique<runtime::FamilyEngine<ModelInstance>>(
        "Mistral 5", options, execution, construct_model(options, execution));
}

} // namespace ninfer::models::mistral5
