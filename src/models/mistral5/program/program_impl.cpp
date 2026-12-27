#include "models/mistral5/program/program_impl.h"
#include "models/mistral5/program/storage/elastic_index.h"
#include "models/context/planning/context_work.h"
#include "models/mistral5/program/planning/graph_profiles.h"
#include "models/mistral5/program/context.h"
#include "ninfer/ops/linear.h"
#include "core/startup.h"
#include "core/device.h"
#include "core/device_scope.h"
#include "core/nvtx.h"
#include "ninfer/ops/target_logprobs.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string_view>
#include <cstdlib>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ninfer::models::mistral5::detail {

static_assert(std::is_nothrow_move_assignable_v<SpeculativeStats>);

namespace {

// Both ranks of a tensor-parallel Program start from zeroed persistent and workspace arenas, so
// the two ranks' KV pages, StateImages and scratch hold identical bytes before their first
// write. A single-device Program's arenas start undefined, as every owner fills what it reads.
ZeroFill tensor_parallel_zero_fill(const SequencePlanImpl& plan) noexcept {
    return plan.peer_persistent ? ZeroFill::Yes : ZeroFill::No;
}

FamilyTraits family_traits() {
    FamilyTraits traits;
    traits.geometry       = PromptGeometry::Sequential;
    traits.requeues_media = true;
    traits.disk_key       = "m5=1";
    return traits;
}

ContextStoreOptions store_options(const SequencePlanImpl& plan) {
    return ContextStoreOptions{
        .capacity               = plan.inputs.capacity,
        .kv_capacity            = plan.kv_capacity,
        .max_concurrency        = plan.inputs.max_concurrency,
        .context_cache          = plan.inputs.context_cache,
        .prefill_chunk          = plan.prefill_chunk,
        .kv_lease_window_tokens = plan.inputs.kv_lease_window_tokens,
        .draft_window           = plan.inputs.draft_window,
        .mtp_drafts =
            plan.inputs.mtp_drafts != 0 ? plan.inputs.mtp_drafts : plan.inputs.draft_window,
        .speculative_backend = plan.inputs.speculative_backend,
        .kv_storage          = plan.inputs.kv_storage,
        .causal_scoring      = plan.inputs.causal_scoring,
    };
}

DeviceContext* peer_device_of(ExecutionContext* execution) noexcept {
    return execution != nullptr && execution->dev[1] ? &*execution->dev[1] : nullptr;
}

} // namespace

std::unique_ptr<ElasticArena> make_index_arena(const PersistentLayout& layout, int device) {
    if (layout.index_bytes == 0) { return nullptr; }
    return std::make_unique<ElasticArena>(device, layout.index_bytes,
                                          elastic_index_ranges(layout.decoder));
}

ProgramImpl::ProgramImpl(const execution::ProgramParameters& parameters_in,
                         const SequencePlanImpl& plan, DeviceContext& device_in,
                         const StartupObserver& startup_observer, ExecutionContext* execution_in,
                         const execution::ProgramParameters* peer_parameters_in)
    : ContextStore(family_traits(), store_options(plan), device_in, peer_device_of(execution_in)),
      parameters(parameters_in), base_prefill_chunk(plan.base_chunk),
      mtp_base_width((plan.inputs.mtp_base_drafts != 0 ? plan.inputs.mtp_base_drafts
                      : plan.inputs.mtp_drafts != 0    ? plan.inputs.mtp_drafts
                                                       : plan.inputs.draft_window) +
                     1U),
      round_columns(plan.inputs.round_columns), use_cuda_graph(plan.inputs.use_cuda_graph),
      kv_payload_bytes(plan.persistent.kv_payload_bytes),
      graph_allowance_bytes(plan.graph_allowance_bytes), workspace_plan(plan.workspace),
      index_arena(make_index_arena(plan.persistent, device_in.device)),
      persistent(plan.persistent.bytes, tensor_parallel_zero_fill(plan)),
      workspace_storage(plan.workspace.rank_capacity(0, plan.inputs.features.vision_rank),
                        tensor_parallel_zero_fill(plan)),
      work(DeviceSpan{workspace_storage.base(), plan.workspace.general_capacity}),
      routed_lane(execution::make_routed_lane(device_in.device, plan.workspace.routed_capacity)),
      round_host(plan.inputs.causal_scoring
                     ? std::nullopt
                     : std::make_optional<PinnedHostBuffer>(sizeof(TokenId))),
      score_logprobs_host(plan.inputs.causal_scoring ? std::make_optional<PinnedHostBuffer>(
                                                           kCausalScoreTile * sizeof(float))
                                                     : std::nullopt),
      ordinary_host(
          !plan.inputs.causal_scoring && plan.inputs.speculative_backend == SpeculativeBackend::None
              ? std::make_optional<PinnedHostBuffer>(sizeof(mistral5::OrdinaryDecodeIngress) +
                                                     sizeof(mistral5::OrdinaryDecodeEgress))
              : std::nullopt),
      mtp_host(plan.inputs.speculative_backend == SpeculativeBackend::Mtp
                   ? std::make_optional<PinnedHostBuffer>(sizeof(mistral5::MtpDecodeIngress) +
                                                          sizeof(mistral5::MtpDecodeEgress))
                   : std::nullopt) {
    if (&parameters != plan.inputs.parameters ||
        parameters.model.options() != plan.inputs.features) {
        throw std::invalid_argument("Program parameters do not match the frozen sequence plan");
    }
    if (workspace_plan.general_capacity == 0 ||
        causal_scoring != plan.persistent.score_hidden.has_value() ||
        causal_scoring != (workspace_plan.causal_score != 0)) {
        throw std::invalid_argument("Mistral 5 workspace plan does not match startup features");
    }
    if (speculative_backend != SpeculativeBackend::None &&
        speculative_backend != SpeculativeBackend::Mtp) {
        throw std::invalid_argument("Mistral 5 speculates with its MTP layer only");
    }
    if (plan.persistent.decoder.host_kv_bytes() != 0) {
        // One Host copy of the K/V for both ranks, mapped for both devices.
        std::vector<int> devices{device.device};
        if (execution_in != nullptr && execution_in->dev[1]) {
            devices.push_back(execution_in->dev[1]->device);
        }
        host_kv = std::make_shared<mistral5::DsaHostKv>(devices, plan.persistent.decoder);
    }
    construct_tensor_parallel(plan, execution_in, peer_parameters_in);
    const DeviceSpan backing = persistent.alloc_bytes(plan.persistent.bytes, 256);
    decoder =
        std::make_unique<mistral5::DecoderState>(backing, plan.persistent.decoder, host_kv, true,
                                                 index_arena ? index_arena->span() : DeviceSpan{});
    state_images =
        std::make_unique<mistral5::StateImageDevicePool>(backing, plan.persistent.state_images);
    // Mirrors first: a mirrored pool's Host records hold both ranks' halves, so every Host layout
    // and logical capacity of the store depends on them.
    if (peer) { attach_tensor_parallel_mirrors(); }
    {
        mistral5::PagedKVCache* backend = backend_kv_cache();
        open_stores({&decoder->text_kv.page_pool(), &decoder->text_kv.execution_tables()},
                    backend != nullptr ? KVPool{&backend->page_pool(), &backend->execution_tables()}
                                       : KVPool{},
                    startup_observer);
    }
    if (plan.persistent.replay_records) {
        replay_records.emplace(backing, *plan.persistent.replay_records);
        replay_fold.emplace(*replay_records, state_images->linear().all_layers_view());
        for (std::int32_t w = 2; w <= replay_records->spec.width; ++w) {
            const auto i = static_cast<std::size_t>(w);
            replay_records_at[i].emplace(replay_records->narrowed(w));
            replay_fold_at[i].emplace(*replay_records_at[i],
                                      state_images->linear().all_layers_view());
        }
    }
    if (replay_records.has_value() != (speculative_backend != SpeculativeBackend::None) ||
        replay_fold.has_value() != replay_records.has_value()) {
        throw std::logic_error("ReplaySSM records do not match the sequence plan");
    }
    if (speculative_backend == SpeculativeBackend::Mtp &&
        (plan.inputs.prompt_lookup || plan.inputs.adaptive_window)) {
        // The draft policy's windows, each a one-row graph family beside the MTP's own
        // (mtp_base_width, every batch size).
        //  - Prompt lookup (--prompt-lookup), as Strata's default serve: windows of one and two
        //    columns more than the MTP's and the widest window (Strata: --spec + 1, + 2 and
        //    --lookup-max-t). A lookup shorter than the MTP's drafts runs in the MTP's own graph.
        //  - Adaptive window (--adaptive-draft N): every window of 2..N + 1 columns, from the
        //    drafts' stated probabilities, and a lookup window may be any of them too.
        lookup_enabled            = plan.inputs.prompt_lookup;
        adaptive_enabled          = plan.inputs.adaptive_window;
        const std::uint32_t t_mtp = mtp_base_width;
        const std::uint32_t t_max = draft_window + 1U;
        if (adaptive_enabled) {
            // The more drafts at the base window and every wider one (mtp_wide_graphs). The window
            // never narrows below the base one: on Flash-Next a column less saves about 1 ms of a
            // 12 ms round and the families for narrow windows cost expert slots.
            for (std::uint32_t w = t_mtp; w <= std::min(mtp_drafts + 1U, t_max); ++w) {
                lookup_widths |= 1U << w;
            }
        }
        if (lookup_enabled) {
            for (const std::uint32_t w : {t_mtp + 1U, t_mtp + 2U, t_max}) {
                if (w > t_mtp && w <= t_max) { lookup_widths |= 1U << w; }
            }
        }
        lookup_policy.emplace(static_cast<int>(t_max));
        lookup_policy->set_sizes(lookup_widths | (1U << t_mtp));
        // A size's first round captures its graph, and a slow round is not its cost.
        lookup_policy->set_robust(true);
        // Adaptive window: drafting more is priced on its own (DraftPolicy::set_base_window).
        if (adaptive_enabled && mtp_drafts + 1U > t_mtp) {
            lookup_policy->set_base_window(static_cast<int>(t_mtp));
        }
    }
    mtp_low_drafts = adaptive_enabled ? mtp_base_width - 1U : mtp_drafts;
    io             = mistral5::RoundState(backing, plan.persistent.round);
    if (io.mtp.has_value() != (speculative_backend == SpeculativeBackend::Mtp)) {
        throw std::logic_error("round-state MTP extension does not match the sequence plan");
    }
    if (io.mtp_decode.has_value() != (speculative_backend == SpeculativeBackend::Mtp)) {
        throw std::logic_error("MTP decode frame does not match the sequence plan");
    }
    if (io.ordinary.has_value() !=
        (!causal_scoring && speculative_backend == SpeculativeBackend::None)) {
        throw std::logic_error("ordinary decode frame does not match the sequence plan");
    }
    prefill_hidden = plan.persistent.prefill_hidden.bind(backing);
    if (plan.persistent.score_hidden) {
        score_hidden = plan.persistent.score_hidden->bind(backing);
    }
    if (plan.persistent.token_counts) {
        token_counts = plan.persistent.token_counts->bind(backing);
    }
    if (plan.persistent.sampling_config) {
        sampling_config = plan.persistent.sampling_config->bind(backing);
    }
    if (plan.persistent.grammar_masks) {
        grammar_masks.bind_slots(plan.persistent.grammar_masks->bind(backing));
    }
    if (plan.persistent.script_mask) {
        grammar_masks.bind_script(plan.persistent.script_mask->bind(backing));
    }

    set_device_i32(io.text_kv_table_row, 0);
    if (!causal_scoring) { set_device_i32(io.backend_kv_table_row, 0); }
    if (!plan.inputs.draft_shortlist.empty()) {
        // The MTP proposals over the draft shortlist, built before the routed experts take the
        // free device memory: the prefix a view of rank 0's output head, the other rows gathered
        // on rank 1 at tp 2 (on rank 0 at tp 1).
        draft_shortlist = std::make_unique<execution::DraftShortlist>(
            plan.inputs.draft_shortlist.c_str(), plan.inputs.draft_shortlist_rows,
            static_cast<std::int32_t>(parameters.model.config().text.vocab_size),
            parameters.text.output_head.weight, device,
            peer ? &peer_parameters->text.output_head.weight : nullptr,
            peer ? &peer->device : nullptr);
        io.draft_shortlist = &draft_shortlist->head();
    }
    if (plan.inputs.head_screen) {
        // Before the routed experts take the free device memory too.
        head_screen = std::make_unique<execution::HeadScreen>(
            parameters.text.output_head.weight, device,
            peer ? &peer_parameters->text.output_head.weight : nullptr,
            peer ? &peer->device : nullptr);
        io.head_screen = &head_screen->view();
    }
    if (peer) { bind_tensor_parallel_execution(); }
    {
        // The routed experts, in the device memory the Program leaves on every rank, less the
        // graphs' allowance and the headroom.
        const auto free_bytes = [](int ordinal) {
            const ScopedCurrentDevice scope(ordinal);
            std::size_t free = 0, total = 0;
            CUDA_CHECK(cudaMemGetInfo(&free, &total));
            return free;
        };
        std::size_t free = free_bytes(device.device);
        if (peer) { free = std::min(free, free_bytes(peer->device.device)); }
        const std::size_t reserved =
            graph_allowance_bytes + plan.inputs.experts.slot_headroom_bytes;
        require_validation_opt_in(plan.inputs.validation);
        routed_experts.construct(*this, plan.inputs.experts,
                                 speculative_backend == SpeculativeBackend::Mtp,
                                 free > reserved ? free - reserved : 0, plan.workspace.prompt,
                                 plan.inputs.validation.expert_freeze, plan.persistent.decoder);
        if (tp_execution) { tp_execution->experts = routed_experts.rank(1); }
    }

    host_tokens = round_host ? static_cast<TokenId*>(round_host->data()) : nullptr;
    if (ordinary_host) {
        ordinary_host_ingress =
            static_cast<mistral5::OrdinaryDecodeIngress*>(ordinary_host->data());
        ordinary_host_egress = reinterpret_cast<mistral5::OrdinaryDecodeEgress*>(
            static_cast<unsigned char*>(ordinary_host->data()) +
            sizeof(mistral5::OrdinaryDecodeIngress));
        *ordinary_host_ingress = {};
        *ordinary_host_egress  = {};
    }
    if (mtp_host) {
        mtp_host_ingress = static_cast<mistral5::MtpDecodeIngress*>(mtp_host->data());
        mtp_host_egress  = reinterpret_cast<mistral5::MtpDecodeEgress*>(
            static_cast<unsigned char*>(mtp_host->data()) + sizeof(mistral5::MtpDecodeIngress));
        *mtp_host_ingress = {};
        *mtp_host_egress  = {};
    }
    if (io.mtp) {
        CUDA_CHECK(
            cudaMemsetAsync(io.mtp->position.data, 0, io.mtp->position.bytes(), device.stream));
    }
    if (!causal_scoring) {
        CUDA_CHECK(cudaMemsetAsync(token_counts.data, 0, token_counts.bytes(), device.stream));
        CUDA_CHECK(
            cudaMemsetAsync(sampling_config.data, 0, sampling_config.bytes(), device.stream));
    }
    validation = ValidationHooks::from_options(
        plan.inputs.validation, speculative_backend == SpeculativeBackend::Mtp,
        static_cast<std::size_t>(parameters.model.config().text.vocab_size));
    synchronize_devices();
    if (use_cuda_graph) {
        StartupPhaseScope graph_phase(startup_observer, StartupPhase::CudaGraphPrepare);
        prepare_graphs();
        graph_phase.complete();
    }
    work.reset();
    work.reset_peak();
    if (peer) { peer->work.reset(); }
    workspace_logical_peak_bytes = 0;
    initialize_disk_cache();
}

ProgramImpl::~ProgramImpl() noexcept {
    if (peer) {
        if (peer->device.transfer_stream != nullptr) {
            (void)cudaStreamSynchronize(peer->device.transfer_stream);
        }
        if (peer->device.stream != nullptr) { (void)cudaStreamSynchronize(peer->device.stream); }
    }
    if (device.transfer_stream != nullptr) { (void)cudaStreamSynchronize(device.transfer_stream); }
    if (device.stream != nullptr) { (void)cudaStreamSynchronize(device.stream); }
}

std::vector<float> ProgramImpl::causal_score(PreparedPromptData&& prompt,
                                             std::uint32_t first_target) {
    if (!prompt.vision_items.empty()) {
        throw std::invalid_argument("Mistral 5 scores text prompts only (no images)");
    }
    if (!causal_scoring || !score_hidden || !score_logprobs_host ||
        workspace_plan.causal_score == 0) {
        throw std::logic_error("Program was not constructed for causal scoring");
    }
    if (speculative_backend != SpeculativeBackend::None || use_cuda_graph ||
        context_cache.enabled) {
        throw std::logic_error("causal scoring Program has generation-only startup features");
    }
    const std::size_t token_count_size = prompt.token_ids.size();
    if (token_count_size < 2 || token_count_size > capacity) {
        throw std::invalid_argument("causal score token count must be in [2,capacity]");
    }
    if (first_target == 0 || first_target >= token_count_size) {
        throw std::invalid_argument("causal score first_target is outside the token window");
    }
    const auto token_count                     = static_cast<std::uint32_t>(token_count_size);
    const std::uint32_t predictor_count        = token_count - 1U;
    const std::uint32_t scored_predictor_begin = first_target - 1U;
    const std::uint32_t entitlement            = kv_pages_for_frontier(predictor_count);
    if (entitlement == 0) { throw std::logic_error("causal score has no KV entitlement"); }

    std::optional<StateImageHandle> state;
    std::optional<KVAddressSpaceHandle> address;
    const auto cleanup = [&] {
        bool released = true;
        if (address) {
            if (text_kv_addresses->active(*address)) { text_kv_addresses->deactivate(*address); }
            released = text_kv_addresses->release(*address) && released;
            address.reset();
        }
        if (state) {
            released = state_store->release(*state) && released;
            state.reset();
        }
        if (!released) { throw std::logic_error("causal score resources could not be released"); }
    };

    std::vector<float> output;
    output.reserve(token_count_size - first_target);
    std::vector<TokenId> staged_targets;
    staged_targets.reserve(kCausalScoreTile);
    std::uint32_t staged_columns = 0;

    try {
        state = state_store->reserve_reset(device.stream);
        if (!state) { throw std::bad_alloc(); }
        address = text_kv_addresses->create_active(entitlement, 0, device.stream);
        if (!address) { throw std::bad_alloc(); }
        if (text_kv_addresses->bound_row(*address) != 0) {
            throw std::logic_error("causal score did not bind the unique Main KV row");
        }
        text_kv_addresses->ensure_mapped_to_tokens(*address, predictor_count, device.stream);

        const std::int32_t state_slot = state_store->physical_slot(*state);
        const auto flush              = [&] {
            if (staged_columns == 0) { return; }
            if (staged_columns != staged_targets.size() || staged_columns > kCausalScoreTile) {
                throw std::logic_error("causal score staging has an invalid shape");
            }
            work.reset();
            if (peer) { peer->work.reset(); }
            mark_workspace_usage(workspace_plan.causal_score);
            const auto columns = static_cast<std::int32_t>(staged_columns);
            Tensor logits      = work.alloc(
                DType::BF16, {dimension(parameters.model.config().text.vocab_size), columns});
            Tensor target_ids   = work.alloc(DType::I32, {columns});
            Tensor logprobs     = work.alloc(DType::FP32, {columns});
            const Tensor hidden = score_hidden->slice(1, 0, columns);
            if (peer) {
                project_score_tile_split(hidden, logits);
            } else {
                const execution::LinearParameters& head = parameters.text.output_head;
                auto head_scope                         = work.scope();
                ops::linear(hidden, head.weight, logits, head.policy, work, device.stream);
            }
            CUDA_CHECK(cudaMemcpyAsync(target_ids.data, staged_targets.data(), target_ids.bytes(),
                                                    cudaMemcpyHostToDevice, device.stream));
            ops::target_logprobs(logits, target_ids,
                                              dimension(parameters.model.config().text.vocab_size), logprobs,
                                              device.stream);
            CUDA_CHECK(cudaMemcpyAsync(score_logprobs_host->data(), logprobs.data, logprobs.bytes(),
                                                    cudaMemcpyDeviceToHost, device.stream));
            synchronize_devices();
            const auto* host = static_cast<const float*>(score_logprobs_host->data());
            output.insert(output.end(), host, host + staged_columns);
            staged_targets.clear();
            staged_columns = 0;
            work.reset();
            if (peer) { peer->work.reset(); }
        };

        std::uint32_t cursor = 0;
        while (cursor < predictor_count) {
            const std::uint32_t nominal = std::min(prefill_chunk, predictor_count - cursor);
            // At tp 2 the chunk runs the Text forward on both ranks; rank 1's KV row and StateImage
            // slot are rank 0's, replayed by the mirrors.
            execution::PrefillContext schedule_state{
                {device, parameters, work, state_images->linear(), nullptr, io, prefill_hidden,
                 prefill_chunk, tp_binding(), nullptr, decoder.get(), routed_lane.get(),
                 routed_experts.rank(0)},
                mistral5::execution_view(decoder->text_kv,
                                         text_kv_addresses->execution_row(*address)),
                {},
                decoder->text_kv,
                nullptr,
                cursor,
                nullptr,
                nullptr,
                state_slot,
                state_slot,
                0};
            mark_workspace_usage(workspace_plan.text_prefill);
            const execution::PrefillChunkResult result = execution::prefill_text_chunk(
                schedule_state, std::span<const TokenId>(prompt.token_ids), nominal, std::nullopt,
                false);
            if (result.finalized || result.processed_tokens == 0 ||
                result.processed_tokens > nominal) {
                throw std::logic_error("causal score Prefill made invalid progress");
            }
            const std::uint32_t chunk_begin = cursor;
            cursor += result.processed_tokens;
            text_kv_addresses->commit_frontier(*address, cursor);

            std::uint32_t selected = std::max(chunk_begin, scored_predictor_begin);
            while (selected < cursor) {
                const std::uint32_t available = cursor - selected;
                const std::uint32_t room      = kCausalScoreTile - staged_columns;
                const std::uint32_t count     = std::min(available, room);
                Tensor source =
                    prefill_hidden.slice(1, static_cast<std::int32_t>(selected - chunk_begin),
                                         static_cast<std::int32_t>(count));
                Tensor destination = score_hidden->slice(
                    1, static_cast<std::int32_t>(staged_columns), static_cast<std::int32_t>(count));
                CUDA_CHECK(::ninfer::memcpy_device_async(destination.data, source.data,
                                                         source.bytes(), device.stream));
                for (std::uint32_t column = 0; column < count; ++column) {
                    staged_targets.push_back(prompt.token_ids[selected + column + 1U]);
                }
                selected += count;
                staged_columns += count;
                if (staged_columns == kCausalScoreTile) { flush(); }
            }
        }
        flush();
        if (output.size() != token_count_size - first_target) {
            throw std::logic_error("causal score produced the wrong number of logprobs");
        }
        cleanup();
        return output;
    } catch (...) {
        try {
            synchronize_devices();
        } catch (...) {}
        work.reset();
        if (peer) { peer->work.reset(); }
        try {
            cleanup();
        } catch (...) {}
        throw;
    }
}

MemorySummary ProgramImpl::memory_summary() const noexcept {
    MemorySummary out;
    out.device          = device.device;
    out.max_context     = capacity;
    out.kv_capacity     = kv_capacity;
    out.kv_cache        = kv_storage;
    const auto& weights = parameters.model.storage_stats();
    // The summary describes rank 0's device; at tp 2 the model's total spans both ranks.
    const std::size_t weight_bytes =
        peer ? weights.per_device_capacity_bytes[0] : weights.device_capacity_bytes;
    out.weights = ArenaMemorySummary{weight_bytes, weight_bytes, weight_bytes};
    out.sequence =
        ArenaMemorySummary{persistent.capacity(), persistent.used(), persistent.peak_used()};
    // Rank 0's workspace.
    out.workspace                    = ArenaMemorySummary{workspace_storage.capacity(), work.used(),
                                       std::max(work.peak_used(), workspace_logical_peak_bytes)};
    out.workspace_logical_peak_bytes = workspace_logical_peak_bytes;
    out.cuda_graph_allowance_bytes   = graph_allowance_bytes;
    out.cuda_graph_observed_bytes    = graph_observed_bytes;
    out.kv_payload_bytes             = kv_payload_bytes;
    out.prefill_chunk                = prefill_chunk;
    out.base_prefill_chunk           = prefill_chunk;
    if (base_prefill_chunk > 0) {
        // The widest chunk the offload backend lends a workspace for now (the planned base chunk
        // when it lends none).
        out.base_prefill_chunk                    = base_prefill_chunk;
        out.prefill_chunk                         = base_prefill_chunk;
        const execution::M5RoutedExperts* backend = routed_experts.experts.get();
        if (backend != nullptr &&
            backend->prompt_arena_columns() <= static_cast<std::int32_t>(base_prefill_chunk)) {
            out.prefill_chunk = std::min(
                prefill_chunk, static_cast<std::uint32_t>(backend->prompt_chunk_columns()));
        }
    }
    if (host_state_images) {
        out.host_state_capacity_slots = host_state_images->capacity();
        out.host_state_occupied_slots = host_state_images->occupied();
    }
    if (host_kv_arena) {
        out.host_kv_capacity_bytes = host_kv_arena->capacity_bytes();
        out.host_kv_occupied_bytes = host_kv_arena->occupied_bytes();
    }
    out.routed_expert_slots       = routed_experts.expert_slots;
    out.routed_expert_pool_bytes  = routed_experts.expert_pool_bytes;
    out.routed_expert_publish_lag = routed_experts.expert_publish_lag;
    return out;
}

void ProgramImpl::reset_memory_peaks() noexcept {
    persistent.reset_peak();
    work.reset_peak();
    workspace_logical_peak_bytes = work.used();
}


} // namespace ninfer::models::mistral5::detail

namespace ninfer::models::mistral5::detail {

void ProgramImpl::validate_prompt(const PreparedPromptData& prompt) const {
    for (const TokenId id : prompt.token_ids) {
        if (id < 0 || id >= execution::dimension(parameters.model.config().text.vocab_size)) {
            throw std::invalid_argument("prompt contains token outside the public token domain");
        }
    }
}

void ProgramImpl::start_media_prefill(RequestControl::Prefill& prefill) {
    if (!prefill.media) { return; }
    PreparedPromptData& prompt = prefill.prompt;
    const auto& config         = parameters.model.config().vision;
    if (!config || !parameters.vision || !workspace_plan.vision) {
        throw std::invalid_argument(
            "Mistral 5 prompt has images but the Engine runs without Vision");
    }
    // The payloads stay with the prompt (the session releases each after its encode): a prompt
    // the admission hands back to the queue keeps all of them.
    const int vision_rank         = tensor_parallel() ? parameters.model.options().vision_rank : 0;
    DeviceContext& encoder_device = vision_rank == 0 ? device : peer->device;
    if (vision_encoder == nullptr) {
        vision_encoder = std::make_unique<execution::VisionEncoder>(encoder_device.device);
    }
    execution::VisionEncoder* encoder           = vision_encoder.get();
    const execution::VisionHostWeights* weights = &*parameters.vision;
    const VisionConfig* tower                   = &*config;
    const std::vector<vision::Item>* items      = &prompt.vision_items;
    auto encode = [encoder, weights, tower, items](std::uint32_t item,
                                                   std::span<const std::uint16_t> patches,
                                                   Tensor& output, const vision::Rank& rank) {
        const vision::Item& source = (*items)[item];
        encoder->encode_image(*tower, *weights, source.grid.height, source.grid.width, patches,
                              output, rank.workspace, *rank.plan, rank.device->stream);
    };
    const DeviceSpan workspace{workspace_storage.base(), workspace_storage.capacity()};
    if (tensor_parallel()) {
        const std::array<vision::Rank, 2> ranks{
            vision::Rank{&device, workspace, workspace_plan.rank_vision(0, vision_rank)},
            vision::Rank{
                &peer->device,
                DeviceSpan{peer->workspace_storage.base(), peer->workspace_storage.capacity()},
                workspace_plan.rank_vision(1, vision_rank)}};
        auto session = std::make_unique<vision::PrefillSession>(
            ranks, vision_rank, prompt.vision_items, prompt.media_payloads, prompt.token_ids.size(),
            std::move(prefill.media->uses), tower->patch_features(), std::move(encode),
            vision_handoff_peak_bytes);
        session->enable_multi_item(workspace_plan.vision->handoff_tokens);
        prefill.vision = std::move(session);
        return;
    }
    const std::array<vision::Rank, 1> ranks{
        vision::Rank{&device, workspace, &*workspace_plan.vision}};
    auto session = std::make_unique<vision::PrefillSession>(
        ranks, 0, prompt.vision_items, prompt.media_payloads, prompt.token_ids.size(),
        std::move(prefill.media->uses), tower->patch_features(), std::move(encode),
        vision_handoff_peak_bytes);
    session->enable_multi_item(workspace_plan.vision->handoff_tokens);
    prefill.vision = std::move(session);
}

bool ProgramImpl::sampling_bypass_hooks() const noexcept {
    return validation && validation->bypasses_sampling();
}

} // namespace ninfer::models::mistral5::detail
