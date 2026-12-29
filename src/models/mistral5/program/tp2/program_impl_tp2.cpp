// The two-device (tp 2) parts of ProgramImpl (program_impl.h): its construction, rank 1's runtime,
// the KV/StateImage mirrors, the mailbox probe and step-down, and the vocabulary-split scoring
// head. The constructor (program_impl.cpp) calls construct_tensor_parallel() and
// bind_tensor_parallel_execution() at its tp 2 steps.

#include "models/mistral5/program/program_impl.h"

#include "core/device.h"
#include "core/device_scope.h"
#include "models/mistral5/execution/text_context.h"
#include "models/mistral5/program/tp2/eager_transport.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::models::mistral5::detail {

namespace {

// The mailbox slots. Every captured exchange of a round is an activation of at most (K+1) columns
// per request: the mixer and FFN outputs (BF16 [hidden, columns]) and the routed partial (FP32
// [latent, columns]) of the verification forward, the last two in one exchange
// (allreduce_sum_pair). The ordinary slot carries that pair of one request; with `batch` the wide
// slots (PeerMailbox, WIDE SLOTS) carry a full batch of `max_concurrency` requests, so the batched
// rounds stay on the mailbox instead of the staged copies inside the same graph: without P2P the
// mailbox beats the staged copies at these widths (tools/tp2/mailbox_probe.cu). Returns the wide
// slot's bytes, 0 for none.
std::size_t tp2_mailbox_wide_slot_bytes(std::size_t request_bytes, std::uint32_t max_concurrency) {
    return max_concurrency > 1 ? request_bytes * max_concurrency : 0;
}

// Bytes of the next GEMM's weights one decode exchange prefetches into L2 (PeerMailbox,
// set_l2_prefetch): about what the DRAM moves during the exchange's PCIe round trip.
constexpr std::size_t kExchangePrefetchBytes = std::size_t{12288} << 10;

} // namespace

const PersistentLayout& ProgramImpl::PeerRuntime::layout(const SequencePlanImpl& plan) {
    if (!plan.peer_persistent) {
        throw std::logic_error("tensor-parallel plan has no rank 1 persistent layout");
    }
    return *plan.peer_persistent;
}

ProgramImpl::PeerRuntime::PeerRuntime(DeviceContext& peer_device, const SequencePlanImpl& plan,
                                      std::shared_ptr<mistral5::DsaHostKv> host_kv)
    : device(peer_device), index_arena(make_index_arena(layout(plan), peer_device.device)),
      persistent(layout(plan).bytes, ZeroFill::Yes),
      workspace_storage(plan.workspace.rank_capacity(1, plan.inputs.features.vision_rank),
                        ZeroFill::Yes),
      work(DeviceSpan{workspace_storage.base(), plan.workspace.general_capacity}),
      routed_lane(execution::make_routed_lane(peer_device.device, plan.workspace.routed_capacity)) {
    const PersistentLayout& own = layout(plan);
    const DeviceSpan backing    = persistent.alloc_bytes(own.bytes, 256);
    // Rank 1 reads and writes rank 0's Host K/V planes; rank 0 hands out and backs the pages.
    decoder =
        std::make_unique<mistral5::DecoderState>(backing, own.decoder, std::move(host_kv), false,
                                                 index_arena ? index_arena->span() : DeviceSpan{});
    state_images = std::make_unique<mistral5::StateImageDevicePool>(backing, own.state_images);
    if (own.replay_records) {
        replay_records.emplace(backing, *own.replay_records);
        replay_fold.emplace(*replay_records, state_images->linear().all_layers_view());
        for (std::int32_t w = 2; w <= replay_records->spec.width; ++w) {
            const auto i = static_cast<std::size_t>(w);
            replay_records_at[i].emplace(replay_records->narrowed(w));
            replay_fold_at[i].emplace(*replay_records_at[i],
                                      state_images->linear().all_layers_view());
        }
    }
    io             = mistral5::RoundState(backing, own.round);
    prefill_hidden = own.prefill_hidden.bind(backing);
    if (own.score_hidden) { score_hidden = own.score_hidden->bind(backing); }
    // A scoring Program decodes nothing: its round state has no decode frame.
    if (static_cast<int>(io.ordinary.has_value()) + static_cast<int>(io.mtp_decode.has_value()) !=
        (plan.inputs.causal_scoring ? 0 : 1)) {
        throw std::logic_error(
            "tensor-parallel rank 1 needs exactly one of the ordinary and MTP decode frames");
    }
    if (io.ordinary) { ordinary = execution::ordinary_peer_frame(*io.ordinary); }
}

void ProgramImpl::construct_tensor_parallel(
    const SequencePlanImpl& plan, ExecutionContext* execution_in,
    const execution::ProgramParameters* peer_parameters_in) {
    if (plan.inputs.tp != 1 && plan.inputs.tp != execution::kTensorParallelWidth) {
        throw std::invalid_argument("Mistral 5 Program tensor-parallel width must be 1 or 2");
    }
    if ((plan.inputs.tp == execution::kTensorParallelWidth) !=
            (execution_in != nullptr && peer_parameters_in != nullptr) ||
        (execution_in != nullptr && execution_in->tp != plan.inputs.tp)) {
        throw std::invalid_argument(
            "Mistral 5 Program execution context does not match the sequence plan width");
    }
    if (execution_in != nullptr) {
        if (!execution_in->dev[0] || !execution_in->dev[1] || &*execution_in->dev[0] != &device ||
            &peer_parameters_in->model != &parameters.model || peer_parameters_in->device != 1 ||
            parameters.device != 0 || parameters.model.device_count() != plan.inputs.tp) {
            throw std::invalid_argument(
                "tensor-parallel Program requires rank 0 and rank 1 Parameters of one two-device "
                "Model on its ExecutionContext");
        }
        execution_context = execution_in;
        peer_parameters   = peer_parameters_in;
        {
            // cudaMalloc is neither stream-ordered nor capturable: rank 1's storage is allocated
            // once, here, with rank 1 current.
            const ScopedCurrentDevice rank1(execution_context->dev[1]->device);
            peer = std::make_unique<PeerRuntime>(*execution_context->dev[1], plan, host_kv);
            peer_events.emplace(*execution_context);
            // Eager exchanges (prefill chunks) through pinned host buffers, asynchronously,
            // instead of the driver-staged peer copy that blocks the host per call. That copy is
            // only staged without P2P: with peer access it is a direct device-to-device copy and
            // faster than two host hops (more than twice the prefill throughput on a P2P board).
            // So with P2P the direct copy stays, except with elastic indexer keys
            // (eager_transport.h).
            // enable_peer_access() only reports here: the Engine enabled it already, idempotently.
            // With peer access and no HostExchange the split-phase sums take ops::PeerLanes (the
            // direct copy on a side stream per rank), as eager_transport.h decides.
            const bool peer_access = ops::enable_peer_access(*execution_context);
            const Tp2EagerTransport eager =
                tp2_eager_transport(peer_access, plan.persistent.index_bytes != 0);
            if (eager.host_exchange) {
                // All of its page-locked memory now, for the widest prompt chunk, round and
                // logits the plan runs: serving allocates none, and a budget too small for it
                // stops the startup here instead of a prompt later.
                const std::uint32_t prompt = std::min(plan.prefill_chunk, plan.inputs.capacity);
                const std::uint32_t round  = max_concurrency * (draft_window + 1U);
                const std::uint32_t logits =
                    std::max(round, causal_scoring ? kCausalScoreTile : 1U);
                const TextConfig& text   = parameters.model.config().text;
                const std::int32_t rows1 = peer_parameters->text.output_head.weight.n;
                // Prefill streaming uploads each layer's experts beside the exchanges.
                const RoutedExpertOptions& experts = plan.inputs.experts;
                const bool streaming = experts.backend == RoutedExpertBackend::Offload &&
                                       experts.stream_min_tokens != 0;
                const std::uint32_t pass_chunks =
                    plan.base_chunk > 0 ? experts.prompt_pass_chunks : 1U;
                try {
                    host_exchange.emplace(*execution_context,
                                          execution::host_exchange_capacity(
                                              text, prompt, round, logits, rows1, pass_chunks),
                                          ops::HostExchange::kChunkBytes, streaming);
                } catch (const std::runtime_error& error) {
                    // Name what sizes the buffers most, and a flag only where one lowers it.
                    std::string cause;
                    switch (execution::host_exchange_bound(text, prompt, round, logits, rows1)) {
                    case execution::HostExchangeBound::PromptChunk:
                        cause = plan.base_chunk > 0
                                    ? "the routed experts' prompt chunk of " +
                                          std::to_string(prompt) + " columns, which no flag sets"
                                    : "--prefill-chunk (" + std::to_string(prompt) +
                                          " here); a smaller one lowers it";
                        break;
                    case execution::HostExchangeBound::Logits:
                        if (causal_scoring) {
                            cause = "the scoring tile of " + std::to_string(logits) +
                                    " logit columns, which no flag sets";
                            break;
                        }
                        [[fallthrough]];
                    case execution::HostExchangeBound::Round:
                        cause = (draft_window > kMaximumMtpDraftTokens
                                     ? "the widest lookup window of --prompt-lookup ("
                                     : "--max-concurrency x (--draft-tokens + 1) (") +
                                std::to_string(round) + " columns here); fewer lower it";
                        break;
                    }
                    throw std::runtime_error(std::string(error.what()) + ". Mostly sized by " +
                                             cause);
                }
                peer_events->attach_host_exchange(&*host_exchange);
            }
            if (eager.peer_lanes) {
                peer_lanes.emplace(*execution_context, eager.peer_lanes_direct);
                peer_events->attach_peer_lanes(&*peer_lanes);
            }
            tp_transport_status.eager_transport =
                eager.host_exchange ? "pinned host exchange" : "direct peer copies";
            if (use_cuda_graph) {
                graph_bridge.emplace(execution_context->dev[0]->device,
                                     execution_context->dev[1]->device);
                if (plan.inputs.tp_mailbox) {
                    // One slot carries one request's widest exchange over the K+1 verification
                    // columns: the BF16 [hidden] FFN output with the FP32 [latent] routed partial
                    // (allreduce_sum_pair); the wide slots a full batch's.
                    const TextConfig& text       = parameters.model.config().text;
                    const std::size_t columns    = static_cast<std::size_t>(draft_window) + 1U;
                    const std::size_t slot_bytes = ops::PeerMailbox::pair_bytes(
                        columns * text.hidden_size * sizeof(std::uint16_t),
                        columns * text.expert_latent * sizeof(float));
                    const std::size_t wide_slot_bytes =
                        tp2_mailbox_wide_slot_bytes(slot_bytes, max_concurrency);
                    peer_mailbox.emplace(*execution_context, slot_bytes, 2, wide_slot_bytes);
                    peer_mailbox->set_release_dependents(false);
                    // Decode exchanges prefetch the leading rows of the next GEMM's
                    // weights into L2 while they wait on PCIe (PeerMailbox::set_l2_prefetch;
                    // the dense text forward names them); timings only, never a result bit.
                    peer_mailbox->set_l2_prefetch_budget(kExchangePrefetchBytes);
                    peer_events->attach_mailbox(&*peer_mailbox);
                    tp_transport_status.slot_bytes = peer_mailbox->max_bytes();
                    probe_peer_mailbox();
                } else {
                    tp_transport_status.transport = "copies";
                }
            } else {
                tp_transport_status.transport = "copies";
            }
        }
    }
}

void ProgramImpl::bind_tensor_parallel_execution() {
    set_peer_i32(peer->io.text_kv_table_row, 0);
    if (!causal_scoring) { set_peer_i32(peer->io.backend_kv_table_row, 0); }
    const bool mtp         = speculative_backend == SpeculativeBackend::Mtp;
    const bool speculative = speculative_backend != SpeculativeBackend::None;
    if (mtp && (!peer->io.mtp || !peer->io.mtp_decode || !peer->replay_records ||
                peer->decoder->mtp_cache() == nullptr)) {
        throw std::logic_error("tensor-parallel rank 1 has no MTP storage");
    }
    tp_execution.emplace(execution::TpExecution{
        .execution            = execution_context,
        .events               = &*peer_events,
        .parameters           = peer_parameters,
        .work                 = &peer->work,
        .linear_attention     = &peer->state_images->linear(),
        .text_cache           = &peer->decoder->text_kv,
        .text_kv_table_row    = peer->io.text_kv_table_row,
        .ordinary             = peer->io.ordinary ? &peer->ordinary : nullptr,
        .replay_records       = speculative ? &*peer->replay_records : nullptr,
        .mtp_cache            = mtp ? peer->decoder->mtp_cache() : nullptr,
        .mtp_kv               = {},
        .backend_kv_table_row = mtp ? peer->io.backend_kv_table_row : Tensor{},
        .mtp                  = mtp ? &*peer->io.mtp : nullptr,
        .prefill_hidden       = mtp ? peer->prefill_hidden : Tensor{},
        .decoder              = peer->decoder.get(),
        .routed               = peer->routed_lane.get(),
    });
}

void ProgramImpl::attach_tensor_parallel_mirrors() {
    // Rank 0's pools own all page, row and slot bookkeeping; every physical mutation they issue
    // (page zero/copy, execution-row acquire/release/publication, StateImage zero/copy) is
    // replayed at the same indices on rank 1's pool, on rank 1's stream. Attached before any
    // mutation, so both ranks start from the same, empty addressing. Host transfers move rank 1's
    // half on rank 1's transfer stream; the context transfer events order and await it.
    const DeviceContext& rank1 = peer->device;
    {
        const ScopedCurrentDevice scope(rank1.device);
        peer_transfer_order_.emplace(rank1);
    }
    // The KV is replicated (both ranks write the same bytes): a parked Host page
    // keeps one copy, which both ranks restore.
    const DeviceKVMirror where{.device          = rank1.device,
                               .stream          = rank1.stream,
                               .transfer_stream = rank1.transfer_stream,
                               .transfer_order  = &*peer_transfer_order_,
                               .identical       = true};
    decoder->text_kv.page_pool().attach_mirror(peer->decoder->text_kv.page_pool(), where);
    decoder->text_kv.execution_tables().attach_mirror(peer->decoder->text_kv.execution_tables(),
                                                      where);
    if (mistral5::PagedKVCache* mtp = decoder->mtp_cache()) {
        // The MTP rows are leased with the sequence's backend address space; the mirror takes and
        // releases rank 1's lease on the same row with rank 0's.
        mistral5::PagedKVCache* peer_mtp = peer->decoder->mtp_cache();
        if (peer_mtp == nullptr) { throw std::logic_error("tensor-parallel rank 1 has no MTP KV"); }
        mtp->page_pool().attach_mirror(peer_mtp->page_pool(), where);
        mtp->execution_tables().attach_mirror(peer_mtp->execution_tables(), where);
    }
    state_images->attach_mirror(*peer->state_images, rank1.device, rank1.stream,
                                rank1.transfer_stream, &*peer_transfer_order_);
}

std::optional<execution::TpExecution>
ProgramImpl::prefill_tp_binding(const SequenceState& sequence) const {
    if (!tp_execution) { return std::nullopt; }
    execution::TpExecution binding = *tp_execution;
    if (speculative_backend == SpeculativeBackend::Mtp) {
        if (decoder->mtp_cache() == nullptr || !sequence.kv || !sequence.kv->backend ||
            !backend_kv_addresses->active(*sequence.kv->backend)) {
            throw std::logic_error("sequence has no active MTP KV execution mapping");
        }
        const KVExecutionRowLease& row = decoder->mtp_cache()->execution_tables().mirror_row(
            backend_kv_addresses->execution_row(*sequence.kv->backend).handle());
        binding.mtp_kv = mistral5::execution_view(*peer->decoder->mtp_cache(), row);
    }
    return binding;
}

void ProgramImpl::probe_peer_mailbox() {
    // A slow-but-alive mailbox is worse than the copies: every decode step crosses it about
    // twice per layer, so a round trip past this bound would cost more than the staged path.
    constexpr double kMaxRoundTripMs = 50.0;
    constexpr std::size_t kBytes     = 4096; // whole 16-byte vectors, inside every slot
    constexpr std::int32_t kElements = static_cast<std::int32_t>(kBytes / sizeof(std::uint16_t));
    DeviceContext& rank0             = *execution_context->dev[0];
    DeviceContext& rank1             = *execution_context->dev[1];

    struct Scratch {
        int device    = 0;
        void* buffer  = nullptr;
        void* staging = nullptr;

        explicit Scratch(int device_in) : device(device_in) {
            const ScopedCurrentDevice current(device);
            CUDA_CHECK(cudaMalloc(&buffer, kBytes));
            CUDA_CHECK(cudaMalloc(&staging, kBytes));
            CUDA_CHECK(cudaMemset(buffer, 0, kBytes));
            CUDA_CHECK(cudaMemset(staging, 0, kBytes));
        }

        ~Scratch() {
            const ScopedCurrentDevice current(device);
            cudaFree(buffer);
            cudaFree(staging);
        }

        Scratch(const Scratch&)            = delete;
        Scratch& operator=(const Scratch&) = delete;
    };

    bool hang         = false;
    bool selected     = true;
    double elapsed_ms = 0.0;
    {
        const Scratch scratch0(rank0.device);
        const Scratch scratch1(rank1.device);
        const std::array<Tensor, 2> buffer{Tensor(scratch0.buffer, DType::BF16, {1, kElements}),
                                           Tensor(scratch1.buffer, DType::BF16, {1, kElements})};
        const std::array<Tensor, 2> staging{Tensor(scratch0.staging, DType::BF16, {1, kElements}),
                                            Tensor(scratch1.staging, DType::BF16, {1, kElements})};
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
        {
            const ScopedCurrentDevice current(rank0.device);
            CUDA_CHECK(cudaDeviceSynchronize());
            {
                const ScopedCurrentDevice peer_sync(rank1.device);
                CUDA_CHECK(cudaDeviceSynchronize());
            }
            const std::uint64_t exchanges = peer_mailbox->captured_exchanges();
            definition.capture(
                rank0.stream,
                [&] {
                    ops::allreduce_sum(buffer, staging, *execution_context, *peer_events);
                    CUDA_CHECK(cudaSetDevice(rank0.device));
                },
                DecodeGraphPeerCapture{.bridge = &*graph_bridge, .stream = rank1.stream});
            // The all-reduce took the mailbox when it took a slot; the staged path takes none.
            selected = peer_mailbox->captured_exchanges() == exchanges + 1;
            executable.instantiate(definition);
            const auto start = std::chrono::steady_clock::now();
            executable.launch(rank0.stream);
            CUDA_CHECK(cudaStreamSynchronize(rank0.stream));
            {
                const ScopedCurrentDevice peer_sync(rank1.device);
                CUDA_CHECK(cudaStreamSynchronize(rank1.stream));
            }
            elapsed_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                    .count();
        }
        hang = peer_mailbox->hang_reported();
    }
    tp_transport_status.probe_ms = elapsed_ms;
    if (!hang && selected && elapsed_ms <= kMaxRoundTripMs) {
        tp_transport_status.transport = "mailbox";
        return;
    }
    if (hang) {
        tp_transport_status.fallback = "the startup probe exchange timed out";
    } else if (!selected) {
        tp_transport_status.fallback = "the startup probe did not capture a mailbox exchange";
    } else {
        tp_transport_status.fallback = "the startup probe exchange took " +
                                       std::to_string(static_cast<long>(elapsed_ms)) + " ms";
    }
    tp_transport_status.transport  = "copies";
    tp_transport_status.slot_bytes = 0;
    peer_events->attach_mailbox(nullptr);
    peer_mailbox.reset();
}

void ProgramImpl::synchronize_devices() const {
    if (peer) { peer->device.synchronize(); }
    device.synchronize();
    if (peer_mailbox && peer_mailbox->hang_reported()) {
        std::string transport = tp_transport_status.transport;
        if (tp_transport_status.probe_ms > 0.0) {
            transport += ", startup probe " +
                         std::to_string(static_cast<long>(tp_transport_status.probe_ms * 1000.0)) +
                         " us";
        }
        throw std::runtime_error("tensor-parallel mailbox exchange timed out waiting for the peer "
                                 "device (captured all-reduces: " +
                                 transport + "); the two ranks' results diverged");
    }
}

bool ProgramImpl::degrade_peer_mailbox(std::string_view when) {
    if (!peer_mailbox || !tp_execution) { return false; }
    // The executables bake in the hung mailbox's slab and words: they go first.
    ordinary_graphs = {};
    mtp_graphs      = {};
    for (DecodeGraphFamily& family : mtp_wide_graphs) { family = {}; }
    for (DecodeGraphFamily& family : mtp_low_graphs) { family = {}; }
    const std::size_t slot_bytes      = peer_mailbox->slot_bytes();
    const std::size_t wide_slot_bytes = peer_mailbox->wide_slot_bytes();
    const bool release_dependents     = peer_mailbox->release_dependents();
    const std::size_t prefetch_budget = peer_mailbox->l2_prefetch_budget();
    peer_events->attach_mailbox(nullptr);
    peer_mailbox.reset();
    const std::string previous = tp_transport_status.transport;
    const std::string reason = "an exchange timed out " + std::string(when) + " (" + previous + ")";
    tp_transport_status.fallback +=
        (tp_transport_status.fallback.empty() ? "" : "; then ") + reason;
    if (speculative_backend == SpeculativeBackend::Mtp && !tp_execution->staged_draft_collectives) {
        tp_execution->staged_draft_collectives = true;
        peer_mailbox.emplace(*execution_context, slot_bytes, 2, wide_slot_bytes);
        peer_mailbox->set_release_dependents(release_dependents);
        peer_mailbox->set_l2_prefetch_budget(prefetch_budget);
        peer_events->attach_mailbox(&*peer_mailbox);
        tp_transport_status.transport = "mailbox, MTP draft on copies";
        return true;
    }
    tp_execution->staged_draft_collectives = false;
    tp_transport_status.transport          = "copies";
    tp_transport_status.slot_bytes         = 0;
    return true;
}

std::string ProgramImpl::recover_peer_transport() {
    if (!peer_mailbox || !peer_mailbox->hang_reported()) {
        throw std::logic_error("no tensor-parallel exchange timed out");
    }
    if (has_context_transaction() || pending_transaction_) {
        throw std::logic_error("the transport cannot step down during a context transaction");
    }
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (active_continuations[lane] < continuation_capacity ||
            requests[lane].lifecycle != Lifecycle::Empty) {
            throw std::logic_error("the transport cannot step down while a request holds a lane");
        }
    }
    // The timed-out poller gave up and the rest of the work retired: both devices are idle.
    if (peer) { peer->device.synchronize(); }
    device.synchronize();
    if (!degrade_peer_mailbox("while serving")) {
        throw std::logic_error("the tensor-parallel transport has nothing left to step down to");
    }
    // The Program holds no request and no retained context: the capture runs as at startup (its
    // StateImages, KV rows and execution-table rows are free, and zeroing every StateImage loses
    // nothing). A hang in a first launch steps down again inside it.
    prepare_graphs();
    return tp_transport_status.transport;
}

void ProgramImpl::set_peer_i32(Tensor& tensor, std::int32_t value) {
    if (!peer) { throw std::logic_error("tensor-parallel rank 1 is unavailable"); }
    const ScopedCurrentDevice rank1(peer->device.device);
    CUDA_CHECK(cudaMemcpyAsync(tensor.data, &value, sizeof(value), cudaMemcpyHostToDevice,
                               peer->device.stream));
}

void ProgramImpl::project_score_tile_split(const Tensor& hidden, const Tensor& logits) {
    // The vocabulary-split output head over the staged columns, as project_split_output_head does
    // for one column: rank 1 copies rank 0's hidden once rank 0's stream has staged it, each rank
    // projects its half, and rank 0 gathers both halves into `logits`.
    const DeviceContext& rank1 = peer->device;
    // The staged columns are contiguous [rows, columns] in rank 1's persistent staging.
    if (static_cast<std::int64_t>(peer->score_hidden.bytes()) <
            static_cast<std::int64_t>(hidden.bytes()) ||
        !hidden.is_contiguous()) {
        throw std::logic_error("tensor-parallel score staging is smaller than the tile");
    }
    Tensor peer_hidden(peer->score_hidden.data, hidden.dtype, {hidden.ne[0], hidden.ne[1]});
    CUDA_CHECK(cudaEventRecord(peer_events->inputs_ready(0), device.stream));
    {
        const ScopedCurrentDevice scope(rank1.device);
        CUDA_CHECK(cudaStreamWaitEvent(rank1.stream, peer_events->inputs_ready(0), 0));
        CUDA_CHECK(::ninfer::memcpy_device_async(peer_hidden.data, hidden.data, hidden.bytes(),
                                                 rank1.stream));
    }
    const execution::LinearParameters& head0 = parameters.text.output_head;
    const execution::LinearParameters& head1 = peer_parameters->text.output_head;
    Tensor gathered                          = logits;
    execution::output_logits_split_rank0({hidden, peer_hidden}, {&head0, &head1}, gathered,
                                         {&work, &peer->work}, *execution_context, *peer_events);
}

} // namespace ninfer::models::mistral5::detail
