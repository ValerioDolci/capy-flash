#include "models/qwen3_5/instance.h"

#include "artifact/reader.h"
#include "core/startup.h"
#include "models/qwen3_5/execution/reasoning_eos_guard.h"
#include "models/qwen3_5/load.h"
#include "models/qwen3_5/load/lora.h"
#include "models/qwen3_5/measurement.h"
#include "models/qwen3_5/program/program.h"
#include "models/vision/engine_options.h"
#include "ninfer/ops/rope.h"
#include "runtime/engine/family_engine.h"
#include "runtime/engine/kv_capacity.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::qwen3_5 {
namespace {
using Clock = std::chrono::steady_clock;

// The Engine option checks at tp 2, before the artifact is read.
void validate_tensor_parallel_options(const EngineOptions& options) {
    // The full output head is split by vocabulary across the ranks, and the DFlash2 candidate
    // ranking has a vocabulary-split form only for the optimized head (ops::linear_topk_split).
    if (options.speculative.backend == SpeculativeBackend::DFlash2 &&
        options.speculative.proposal_head != ProposalHead::Optimized) {
        throw std::invalid_argument(
            "Engine tp 2 DFlash2 requires the optimized proposal head (--lm-head-draft)");
    }
    if (options.kv_cache != KvCacheStorage::BFloat16 &&
        options.kv_cache != KvCacheStorage::Int8Group64 &&
        options.kv_cache != KvCacheStorage::Nvfp4Group16) {
        throw std::invalid_argument("Engine tp 2 supports only bf16, int8 and nvfp4 KV caches");
    }
}

void validate_options(const EngineOptions& options) {
    if (options.loop_contrast.mode != LoopContrast::Off) {
        throw std::invalid_argument("loop contrast needs a looped model (Inkling 2)");
    }
    if (options.artifact_path.empty()) {
        throw std::invalid_argument("Engine artifact_path must not be empty");
    }
    if (options.artifact_path.extension() != ".ninfer") {
        const std::string name = options.artifact_path.filename().string();
        if (const auto part = name.find(".ninfer.part-"); part != std::string::npos) {
            throw std::invalid_argument(name + " is a continuation of a split artifact: pass " +
                                        name.substr(0, part + 7) + " (it finds its parts)");
        }
        throw std::invalid_argument("NInfer accepts only .ninfer artifacts, not " + name);
    }
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    switch (options.kv_capacity.mode) {
    case KvCapacityMode::Explicit:
        if (options.kv_capacity.explicit_tokens == 0) {
            throw std::invalid_argument("Engine explicit kv_capacity must be nonzero");
        }
        if (options.kv_capacity.automatic_headroom_bytes != 0) {
            throw std::invalid_argument(
                "Engine explicit kv_capacity must not carry automatic headroom");
        }
        break;
    case KvCapacityMode::Automatic:
        if (options.kv_capacity.explicit_tokens != 0) {
            throw std::invalid_argument(
                "Engine automatic kv_capacity must not carry explicit tokens");
        }
        break;
    default:
        throw std::invalid_argument("Engine kv_capacity mode is invalid");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumEngineConcurrency) {
        throw std::invalid_argument("Engine max_concurrency must be in [1,16]");
    }
    if (options.max_pending_requests == 0 || options.pending_timeout_ms == 0) {
        throw std::invalid_argument("Engine pending request capacity and timeout must be nonzero");
    }
    vision::validate_engine_options(options, kMaximumMaxVisionTokens);
    if (options.tp == 2) { validate_tensor_parallel_options(options); }
}

} // namespace

ModelInstance::ModelInstance(std::unique_ptr<Model> source, const EngineOptions& options,
                             const lora::Lora* lora)
    : model(std::move(source)), parameters(*model, 0, lora),
      peer_parameters(model->device_count() == 2
                          ? std::make_unique<const execution::Parameters>(*model, 1, lora)
                          : nullptr),
      frontend(make_frontend(
          model->resources(),
          {.chat_template_path       = options.chat_template_path,
           .vision_enabled           = options.enable_vision,
           .max_context              = options.max_context,
           .media_cache_bytes        = options.media_cache_bytes,
           .media_live_bytes         = options.media_live_bytes,
           .media_preprocess_threads = options.media_preprocess_threads,
           .max_item_vision_tokens   = options.max_vision_tokens.value_or(kMaximumMaxVisionTokens),
           .max_prompt_vision_tokens =
               options.max_prompt_vision_tokens.value_or(kDefaultMaxPromptVisionTokens),
           .prefill_splits_at_rewrite_frontiers =
               model->config().text.prefill_splits_at_rewrite_frontiers(),
           .constraint_limits = options.constraint_limits})),
      capacity(options.max_context) {}

ModelInstance::~ModelInstance() = default;

ConstructedModel construct_model(const EngineOptions& requested, ExecutionContext& ranks) {
    if (ranks.tp != requested.tp || !ranks.dev[0]) {
        throw std::invalid_argument("Engine execution context does not match options.tp");
    }
    DeviceContext& device = ranks.primary();
    // Null at tensor-parallel width 1, whose planner and Program take the one device.
    ExecutionContext* const execution = ranks.tp == 2 ? &ranks : nullptr;
    validate_options(requested);
    // The Qwen family's Programs plan up to kMaximumConcurrency requests: a wider Engine is refused
    // here, before the weights load, not by the Program's planner after them.
    if (requested.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("max_concurrency must be in [1,8] on the Qwen models: pass "
                                    "--max-concurrency 1..8");
    }
    // Adjusted below once the routed-expert storage is known (ggml block banks).
    EngineOptions options = requested;
    const auto start      = Clock::now();
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    artifact::Reader reader(options.artifact_path);
    inspect.complete();
    StartupPhaseScope binding(options.startup_observer, StartupPhase::TargetPlan);
    auto plan = plan_load(reader, models::load_options(options));
    // Read and checked before the base weights, so a bad adapter or setting fails at once.
    std::optional<lora::Lora> lora;
    if (!options.lora.path.empty()) {
        loading::validate_lora_options(options);
        lora = loading::load_lora(options.lora, plan.config(), options.tp);
    }
    // The Program page-locks active KV in RAM's Host planes after the weights, inside the same
    // page-locked limit.
    plan.reserve_host_pinned_bytes(active_kv_host_pinned_bytes(plan.config(), options));
    plan.retain_host_weights(options.retained_host_weights);
    binding.complete();
    auto model = execution != nullptr
                     ? materialize_model(std::move(plan), *execution, &options.startup_observer)
                     : materialize_model(std::move(plan), device, &options.startup_observer);
    runtime::synchronize_ranks(ranks);
    StartupPhaseScope frontend(options.startup_observer, StartupPhase::FrontendInitialize);
    auto instance =
        std::make_unique<ModelInstance>(std::move(model), options, lora ? &*lora : nullptr);
    if ((execution != nullptr) != (instance->peer_parameters != nullptr)) {
        throw std::logic_error("loaded Model device count does not match the Engine tp");
    }
    frontend.complete();
    for (const auto& line : resolve_routed_expert_options(
             instance->parameters, execution != nullptr, options.routed_experts)) {
        std::fputs(line.c_str(), stderr);
    }
    StartupPhaseScope planning(options.startup_observer, StartupPhase::TargetFinalize);
    const auto signature    = prefill_signature(*instance->model);
    auto context_cost       = runtime::primary_context_machine_cost(ranks, options, signature);
    const auto make_planner = [&](const EngineOptions& planned) {
        return execution != nullptr
                   ? make_sequence_planner(instance->parameters, *instance->peer_parameters, device,
                                           planned)
                   : make_sequence_planner(instance->parameters, device, planned);
    };
    // Every rank reserves the same per-rank layout and addresses the same KV pages, so one page
    // count is resolved against the tightest rank's own free memory. A rank that allocates less
    // than that layout (the rank without the Vision tower skips its encode workspace) is credited
    // with the difference, so only the tower's rank pays for it.
    const auto budgets_of = [&](const auto& planner) {
        auto budgets = runtime::rank_free_bytes(ranks);
        for (std::size_t rank = 0; rank < budgets.size(); ++rank) {
            budgets[rank] += planner.unallocated_reservation_bytes(static_cast<int>(rank));
        }
        return budgets;
    };
    EngineOptions planned_options = options;
    const std::int64_t slot_bytes = offloaded_expert_slot_bytes(instance->parameters, options);
    if (options.prefill_chunk == 0) {
        // The widest chunk whose plan fits the KV capacity asked for. With offloaded routed
        // experts any chunk fits by taking expert slots, and prompt chunks wider than this one
        // run on workspace the slot pool lends: the narrowest, without trying the others.
        planned_options.prefill_chunk = runtime::kAutomaticPrefillChunks.back();
        if (slot_bytes <= 0) {
            planned_options.prefill_chunk = runtime::widest_fitting(
                runtime::kAutomaticPrefillChunks, options.max_context, [&](std::uint32_t chunk) {
                    EngineOptions candidate = planned_options;
                    candidate.prefill_chunk = chunk;
                    try {
                        auto probe = make_planner(candidate);
                        (void)runtime::resolve_kv_capacity_symmetric(
                            candidate.kv_capacity, probe.capacity_curve(), budgets_of(probe));
                        return true;
                    } catch (const std::exception&) { return false; }
                });
        }
    }
    instance->prefill_chunk = std::min(planned_options.prefill_chunk, options.max_context);
    instance->prefill_chunk_automatic = options.prefill_chunk == 0;
    // Elastic KV: the reservation's KV pool keeps max_context's addresses, but only its first
    // grow step is backed at startup; the rest of its bytes are address space only.
    std::size_t elastic_unbacked = 0;
    // Each elastic KV plane and expert plane may cost one 2 MiB granule more than its bytes.
    constexpr std::size_t kElasticGranule = std::size_t(2) << 20;
    if (options.elastic_kv.enabled && (options.routed_experts.slots_per_layer == 0) !=
                                          (options.routed_experts.elastic_columns == 0)) {
        throw std::invalid_argument("elastic_kv: give both slots_per_layer and elastic_columns, or "
                                    "neither (resolved from the device memory)");
    }
    if (slot_bytes > 0 && options.elastic_kv.enabled) {
        auto probe = make_planner(planned_options);
        // The pool the Program gets: an explicit kv_capacity (above max_context with several
        // requests), else the curve's minimum.
        const runtime::SequenceCapacityCurve& curve = probe.capacity_curve();
        const std::uint32_t pages =
            options.kv_capacity.mode == KvCapacityMode::Explicit && curve.main_page_tokens != 0
                ? std::max(curve.minimum_main_page_groups,
                           static_cast<std::uint32_t>(
                               (static_cast<std::uint64_t>(options.kv_capacity.explicit_tokens) +
                                curve.main_page_tokens - 1U) /
                               curve.main_page_tokens))
                : probe.kv_pool_pages();
        const std::size_t kv_full = probe.kv_pool_bytes(pages);
        const std::uint32_t step  = (options.elastic_kv.grow_tokens + 63U) / 64U;
        const std::size_t kv_init = pages == 0 ? kv_full : kv_full / pages * std::min(step, pages);
        elastic_unbacked          = kv_full - kv_init;
        if (options.routed_experts.slots_per_layer == 0) {
            const auto budgets = budgets_of(probe);
            const auto sizing  = runtime::resolve_kv_capacity_symmetric(
                options.kv_capacity, probe.capacity_curve(), budgets);
            const std::size_t budget = *std::min_element(budgets.begin(), budgets.end());
            const std::size_t slack  = (probe.kv_plane_count() + 16) * kElasticGranule;
            // The Program without KV and without slots, plus the headroom and the extra slots.
            const std::size_t fixed = sizing.runtime_reservation_bytes - kv_full +
                                      options.routed_experts.slot_headroom_bytes + slack +
                                      static_cast<std::size_t>(offloaded_expert_split_bytes(
                                          instance->parameters, options));
            const std::size_t kv_max = options.elastic_kv.kv_budget_bytes > 0
                                           ? std::min(kv_full, options.elastic_kv.kv_budget_bytes)
                                           : kv_full;
            const auto slots_with    = [&](std::size_t kv) -> std::size_t {
                return budget > fixed + kv
                              ? (budget - fixed - kv) / static_cast<std::size_t>(slot_bytes)
                              : 0;
            };
            const std::size_t total = std::min<std::size_t>(slots_with(kv_init), 512);
            // The elastic columns must cover the KV's growth from kv_init to kv_max (plus one
            // granule per KV plane): the arena maps only the base slots, those columns and
            // kv_init, so flooring both slot counts can leave up to one column short and a
            // request near max_context then fails with the device memory exhausted. The total
            // slot count is unchanged: only its split between base slots and elastic columns.
            const std::size_t growth  = kv_max > kv_init ? kv_max - kv_init : 0;
            const std::size_t needed  = growth == 0
                                            ? 0
                                            : (growth + probe.kv_plane_count() * kElasticGranule +
                                              static_cast<std::size_t>(slot_bytes) - 1) /
                                                 static_cast<std::size_t>(slot_bytes);
            const std::size_t covered = total > needed ? total - needed : 0;
            const std::size_t base    = std::min<std::size_t>({slots_with(kv_max), covered, 512});
            if (base == 0) {
                throw std::invalid_argument(
                    "elastic_kv: the KV of max_context (" + std::to_string(kv_max) +
                    " bytes) leaves no expert slot per layer (" + std::to_string(budget) +
                    " bytes free after weights); lower max_context or set kv_budget_bytes");
            }
            planned_options.routed_experts.slots_per_layer = static_cast<std::uint32_t>(base);
            planned_options.routed_experts.elastic_columns =
                static_cast<std::uint32_t>(total - base);
            std::fprintf(
                stderr,
                "elastic KV: %zu base + %zu elastic expert slots per layer, KV %zu bytes at "
                "max context (%zu backed at start, budget %zu); slot %lld bytes, %zu bytes for "
                "slots and KV, KV growth needs %zu columns\n",
                base, total - base, kv_full, kv_init, kv_max, static_cast<long long>(slot_bytes),
                budget > fixed ? budget - fixed : 0, needed);
        }
    } else if (slot_bytes > 0 && options.routed_experts.slots_per_layer == 0) {
        // Offloaded experts: the device memory the rest of the Program leaves, minus the
        // headroom, becomes expert slots (one slot per layer at a time).
        auto probe               = make_planner(planned_options);
        const auto budgets       = budgets_of(probe);
        const auto sizing        = runtime::resolve_kv_capacity_symmetric(options.kv_capacity,
                                                                          probe.capacity_curve(), budgets);
        const std::size_t budget = *std::min_element(budgets.begin(), budgets.end());
        // Each of the pool's four planes may cost one arena alignment more.
        constexpr std::size_t kPoolSlack = std::size_t(1) << 20;
        // The staged miss split's scratch slots come out of the same budget.
        const std::size_t used =
            sizing.runtime_reservation_bytes + options.routed_experts.slot_headroom_bytes +
            kPoolSlack +
            static_cast<std::size_t>(offloaded_expert_split_bytes(instance->parameters, options));
        const std::size_t slots =
            budget > used ? (budget - used) / static_cast<std::size_t>(slot_bytes) : 0;
        if (slots == 0) {
            throw std::invalid_argument(
                "offloaded experts: no device memory left for one expert slot per layer (" +
                std::to_string(budget) + " bytes free after weights, " +
                std::to_string(sizing.runtime_reservation_bytes) + " bytes of Program, " +
                std::to_string(options.routed_experts.slot_headroom_bytes) + " bytes headroom)");
        }
        planned_options.routed_experts.slots_per_layer =
            static_cast<std::uint32_t>(std::min<std::size_t>(slots, 512));
    }
    auto planner      = make_planner(planned_options);
    auto rank_budgets = budgets_of(planner);
    for (auto& b : rank_budgets) { b += elastic_unbacked; }
    auto resolution = [&] {
        try {
            return runtime::resolve_kv_capacity_symmetric(options.kv_capacity,
                                                          planner.capacity_curve(), rank_budgets);
        } catch (const std::invalid_argument& error) {
            // The refusal names what fits; requests are not shrunk silently. Offloaded experts also
            // need slots beside an explicit KV, so there the curve alone does not tell.
            if (options.kv_capacity.mode == KvCapacityMode::Explicit ? slot_bytes > 0
                                                                     : options.elastic_kv.enabled) {
                throw;
            }
            throw std::invalid_argument(
                error.what() + runtime::kv_capacity_hint(
                                   options.kv_capacity, planner.capacity_curve(), rank_budgets,
                                   options.max_concurrency, options.max_context,
                                   [&](const KvCapacityPolicy& kv_capacity, std::uint32_t lanes,
                                       std::uint32_t context) {
                                       EngineOptions candidate   = planned_options;
                                       candidate.kv_capacity     = kv_capacity;
                                       candidate.max_concurrency = lanes;
                                       candidate.max_context     = context;
                                       auto probe                = make_planner(candidate);
                                       (void)runtime::resolve_kv_capacity_symmetric(
                                           kv_capacity, probe.capacity_curve(), budgets_of(probe));
                                   }));
        }
    }();
    auto sequence = std::move(planner).finalize(resolution.main_page_groups);
    if (sequence.device_reservation_bytes() != resolution.runtime_reservation_bytes ||
        sequence.kv_capacity() != resolution.resolved_tokens) {
        throw std::logic_error("resolved KV capacity does not match the finalized Program plan");
    }
    instance->kv_capacity_resolution = resolution;
    planning.complete();
    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    // The YaRN table goes to every rank before the Program runs a kernel; factor 1 removes the one
    // an earlier Engine of this process installed.
    std::vector<int> rope_devices{device.device};
    for (int rank = 1; execution != nullptr && rank < execution->tp; ++rank) {
        rope_devices.push_back(execution->dev[static_cast<std::size_t>(rank)]->device);
    }
    const auto& rope = *instance->parameters.model.config().text.rope_parameters;
    ops::rope_install_text_yarn(rope_devices, options.rope_yarn_factor,
                                options.rope_original_max_position,
                                static_cast<int>(rope.rotary_dim), rope.rope_theta);
    instance->program =
        execution != nullptr
            ? create_program(instance->parameters, *instance->peer_parameters, std::move(sequence),
                             *execution, options.startup_observer)
            : create_program(instance->parameters, std::move(sequence), device,
                             options.startup_observer);
    runtime::synchronize_ranks(ranks);
    if (!options.masked_scripts.empty() && options.purpose == EnginePurpose::Generation) {
        instance->program->install_script_mask(
            instance->frontend.script_token_mask(options.masked_scripts));
    }
    // Resident experts: every rank copied its partition of the expert banks into its pool while
    // the Program was built; nothing reads the host copy any more.
    const std::uint64_t host_released =
        options.routed_experts.backend == RoutedExpertBackend::Resident &&
                instance->model->config().text.qwen4_routed_experts()
            ? instance->model->release_pageable_host_weights()
            : 0;
    program.complete();
    const auto after = runtime::rank_free_bytes(ranks);
    instance->kv_capacity_resolution.available_after_startup_bytes =
        *std::min_element(after.begin(), after.end());
    const auto& stats         = instance->model->storage_stats();
    LoadSummary summary       = runtime::storage_summary(stats, ranks, start);
    const auto& registered    = *instance->model->config().text.registered;
    summary.architecture      = std::string(registered.text);
    summary.turn_anchors      = registered.turn_anchors;
    summary.model_name        = instance->model->info().name;
    summary.chat_format       = chat_format_name(instance->frontend.chat_format());
    summary.reasoning_efforts = reasoning_efforts(instance->frontend.chat_format());
    summary.prefill_signature = signature;
    const auto formats        = runtime::resident_weight_formats(*instance->model);
    summary.weight_formats.assign(formats.begin(), formats.end());
    summary.host_released_bytes        = host_released;
    summary.host_released_mapped_bytes = host_released != 0 ? stats.host_pageable_mapped_bytes : 0;
    summary.context_cost               = std::move(context_cost.summary);
    summary.tp_transport               = instance->program->tp_transport().transport;
    summary.tp_mailbox_probe_ms        = instance->program->tp_transport().probe_ms;
    summary.tp_mailbox_fallback        = instance->program->tp_transport().fallback;
    summary.tp_mailbox_slot_bytes      = instance->program->tp_transport().slot_bytes;
    summary.tp_proposal_head           = instance->program->tp_transport().proposal_head;
    summary.tp_drafter                 = instance->program->tp_transport().drafter;
    summary.tp_eager_transport         = instance->program->tp_transport().eager_transport;
    summary.tp_prefill_overlap         = instance->program->tp_transport().prefill_overlap;
    summary.projection_routes          = execution::projection_routes(instance->parameters);
    if (lora) {
        // The shared experts alternate between the ranks: the larger share.
        summary.lora =
            LoraSummary{.name           = lora->name,
                        .path           = options.lora.path,
                        .scale          = lora->scale,
                        .sites          = lora->sites,
                        .max_rank       = lora->max_rank,
                        .bytes_per_rank = std::max(lora->rank_bytes(0), lora->rank_bytes(1))};
    }
    return {std::move(instance), std::move(summary), std::move(context_cost.model)};
}

namespace {

// The common Engine with what only this family has: the reasoning EOS guard and the host weights
// kept across an unload.
class QwenEngine final : public runtime::FamilyEngine<ModelInstance> {
public:
    using FamilyEngine::FamilyEngine;

    void configure_reasoning_eos_guard(bool enabled) override {
        execution::ReasoningEosGuardConfig config;
        config.enabled = enabled;
        if (enabled) {
            const ReasoningGuardTokens tokens = reasoning_guard_tokens();
            if (tokens.stop_token_ids.empty() || tokens.stop_token_ids.size() > 2) {
                throw std::invalid_argument(
                    "reasoning EOS guard supports one or two terminal tokens");
            }
            config.banned0    = tokens.stop_token_ids[0];
            config.banned1    = tokens.stop_token_ids.size() > 1 ? tokens.stop_token_ids[1] : -1;
            config.think_open = tokens.think_open;
        }
        execution::configure_reasoning_eos_guard(std::move(config));
    }

    std::uint64_t reasoning_eos_guard_replacements() const noexcept override {
        return execution::reasoning_eos_guard_replacements();
    }

    std::shared_ptr<artifact::RetainedHostWeights> release_host_weights() override {
        return instance().model->release_host_weights();
    }
};

} // namespace

std::unique_ptr<runtime::EngineFamily> start_engine(const EngineOptions& options,
                                                    ExecutionContext& execution) {
    return std::make_unique<QwenEngine>("Qwen", options, execution,
                                        construct_model(options, execution));
}

} // namespace ninfer::models::qwen3_5
