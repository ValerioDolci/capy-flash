#include "models/mistral5/execution/text_context.h"

#include "core/checked.h"
#include "core/device_scope.h"
#include "core/nvtx.h"
#include "models/mistral5/execution/draft_shortlist.h"
#include "models/mistral5/execution/forward/mtp.h"
#include "models/mistral5/execution/head_screen.h"
#include "models/mistral5/execution/tp.h"
#include "models/mistral5/program/round_buffers.h"
#include "models/mistral5/program/speculative/mtp_alignment.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/position.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/speculative_round.h"
#include "ninfer/ops/scalar.h"
#include "ninfer/ops/m5_head.h"
#include "ninfer/ops/target_logprobs.h"
#include "ops/launcher/concat_rows.h"
#include "runtime/contract/execution.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::mistral5::execution {

std::size_t prompt_pass_chunk_bytes(const TextConfig& config, std::int32_t columns, int tp) {
    const std::int32_t H = dimension(config.hidden_size);
    WorkspaceLayoutBuilder chunk;
    // TextContext::prefill_chunk: ids, positions, x_final and the state selectors.
    (void)chunk.alloc(DType::I32, {columns});
    (void)chunk.alloc(DType::I32, {columns});
    (void)chunk.alloc(DType::BF16, {H, columns});
    (void)chunk.alloc(DType::I32, {1});
    (void)chunk.alloc(DType::I32, {1});
    // Forward::run_pass: S and the pending write's operands.
    (void)chunk.alloc(DType::FP32, {H, 3, columns});
    (void)chunk.alloc(DType::BF16, {H, columns});
    (void)chunk.alloc(DType::BF16, {H, columns});
    if (tp == 2) {
        // Overlapped exchanges: the shortcut, the staging, the routed partial and its staging.
        const std::int32_t L = dimension(config.expert_latent);
        (void)chunk.alloc(DType::BF16, {H, columns});
        (void)chunk.alloc(DType::BF16, {H, columns});
        (void)chunk.alloc(DType::FP32, {L, columns});
        (void)chunk.alloc(DType::FP32, {L, columns});
    }
    return chunk.peak_bytes(4096);
}

namespace {

void require_shape(const Tensor& t, DType dtype, std::initializer_list<std::int32_t> shape,
                   const char* label) {
    bool ok          = t.data != nullptr && t.dtype == dtype && t.is_contiguous();
    std::size_t axis = 0;
    for (const std::int32_t extent : shape) { ok = ok && t.ne[axis++] == extent; }
    for (; axis < 4; ++axis) { ok = ok && t.ne[axis] == 1; }
    if (!ok) { throw std::invalid_argument(std::string("Mistral 5 Text call: ") + label); }
}

// Every rank's arena scope for the lifetime of one call.
class RankScopes {
public:
    explicit RankScopes(const std::array<WorkspaceArena*, 2>& arenas) {
        for (std::size_t r = 0; r < arenas.size(); ++r) {
            if (arenas[r] != nullptr) { scopes_[r].emplace(arenas[r]->scope()); }
        }
    }

private:
    std::array<std::optional<WorkspaceArena::Scope>, 2> scopes_;
};

// One prompt chunk wider than the Program's arenas runs on device memory the expert backend lends
// (M5RoutedExperts::prompt_workspace). The arena objects belong to the Program; for the chunk each
// is moved aside and replaced by a non-owning arena over its part of the lent span, and restored
// afterwards (on unwinding after the expert window, declared later, waited for the devices).
class ArenaLoan {
public:
    ArenaLoan() = default;

    ~ArenaLoan() { restore(); }

    ArenaLoan(const ArenaLoan&)            = delete;
    ArenaLoan& operator=(const ArenaLoan&) = delete;

    void lend(WorkspaceArena& arena, DeviceSpan span) {
        if (target_ != nullptr) { throw std::logic_error("Mistral 5 arena loan already taken"); }
        saved_.emplace(std::move(arena));
        target_ = &arena;
        arena   = WorkspaceArena(span);
    }

    void restore() noexcept {
        if (target_ == nullptr) { return; }
        *target_ = std::move(*saved_);
        saved_.reset();
        target_ = nullptr;
    }

private:
    WorkspaceArena* target_ = nullptr;
    std::optional<WorkspaceArena> saved_;
};

} // namespace

OrdinaryPeerFrame ordinary_peer_frame(const mistral5::OrdinaryDecodeState& frame) {
    return {frame.tokens, frame.cache_positions, frame.text_kv_table_rows, frame.state_source_slots,
            frame.state_destination_slots};
}

namespace {

struct HostExchangeTerms {
    std::size_t prompt = 0, round = 0, logits = 0;
};

HostExchangeTerms host_exchange_terms(const TextConfig& config, std::uint32_t prompt_columns,
                                      std::uint32_t round_columns, std::uint32_t logit_columns,
                                      std::int32_t peer_head_rows) {
    HostExchangeTerms terms;
    terms.prompt = exchange_column_bytes(config) * prompt_columns;
    terms.round  = exchange_column_bytes(config) * round_columns;
    terms.logits = static_cast<std::size_t>(peer_head_rows) * logit_columns * sizeof(float);
    return terms;
}

} // namespace

ops::HostExchange::Capacity
host_exchange_capacity(const TextConfig& config, std::uint32_t prompt_columns,
                       std::uint32_t round_columns, std::uint32_t logit_columns,
                       std::int32_t peer_head_rows, std::uint32_t pass_chunks) {
    const HostExchangeTerms terms =
        host_exchange_terms(config, prompt_columns, round_columns, logit_columns, peer_head_rows);
    ops::HostExchange::Capacity capacity;
    capacity.call_bytes = std::max({terms.prompt, terms.round, terms.logits});
    if (pass_chunks > 1) {
        const std::size_t lanes = std::min<std::size_t>(pass_chunks, kPassOverlapChunks);
        const auto columns      = std::min<std::size_t>(prompt_columns, kPassOverlapColumns);
        std::fill_n(capacity.lane_bytes.begin(), lanes,
                    std::size_t(config.hidden_size) * columns * sizeof(std::uint16_t));
        std::fill_n(capacity.lane_bytes.begin() + kPassOverlapChunks, lanes,
                    std::size_t(config.expert_latent) * columns * sizeof(float));
    }
    return capacity;
}

HostExchangeBound host_exchange_bound(const TextConfig& config, std::uint32_t prompt_columns,
                                      std::uint32_t round_columns, std::uint32_t logit_columns,
                                      std::int32_t peer_head_rows) {
    const HostExchangeTerms terms =
        host_exchange_terms(config, prompt_columns, round_columns, logit_columns, peer_head_rows);
    if (terms.logits > terms.prompt && terms.logits >= terms.round) {
        return HostExchangeBound::Logits;
    }
    return terms.round > terms.prompt ? HostExchangeBound::Round : HostExchangeBound::PromptChunk;
}

std::size_t output_head_split_workspace_bytes(const LinearParameters& shard, std::int32_t first,
                                              std::int32_t last) {
    return ops::linear_workspace_capacity_bytes(shard.weight.qtype, shard.weight.n, shard.weight.k,
                                                shard.policy, first, last);
}

// ---- Expert windows ----------------------------------------------------------------------------

ExpertWindow::ExpertWindow(std::array<const RankExperts*, 2> experts,
                           std::array<cudaStream_t, 2> streams, std::array<int, 2> devices,
                           M5Window kind)
    : streams_(streams), devices_(devices) {
    for (std::size_t r = 0; r < 2; ++r) {
        backends_[r] = experts[r] != nullptr ? experts[r]->backend : nullptr;
    }
    if (backends_[0] == nullptr && backends_[1] == nullptr) { return; }
    if (backends_[0] != nullptr) { backends_[0]->begin_window(streams_[0], kind); }
    if (backends_[1] != nullptr) {
        try {
            const ScopedCurrentDevice rank1(devices_[1]);
            backends_[1]->begin_window(streams_[1], kind);
        } catch (...) {
            if (backends_[0] != nullptr) { backends_[0]->abandon_window(streams_[0]); }
            throw;
        }
    }
    open_ = true;
}

ExpertWindow::~ExpertWindow() {
    if (!open_) { return; }
    if (backends_[0] != nullptr) { backends_[0]->abandon_window(streams_[0]); }
    if (backends_[1] != nullptr) {
        try {
            const ScopedCurrentDevice rank1(devices_[1]);
            backends_[1]->abandon_window(streams_[1]);
        } catch (...) {}
    }
}

void ExpertWindow::observe() {
    if (!open_) { return; }
    if (backends_[0] != nullptr) { backends_[0]->observe_window(streams_[0]); }
    if (backends_[1] != nullptr) {
        const ScopedCurrentDevice rank1(devices_[1]);
        backends_[1]->observe_window(streams_[1]);
    }
}

void ExpertWindow::end() {
    if (!open_) { return; }
    open_ = false;
    if (backends_[0] != nullptr) { backends_[0]->end_window(streams_[0]); }
    if (backends_[1] != nullptr) {
        const ScopedCurrentDevice rank1(devices_[1]);
        backends_[1]->end_window(streams_[1]);
    }
}

// ---- Construction and rank operands ---------------------------------------------------------

TextContext::TextContext(DeviceContext& ctx, const ProgramParameters& parameters,
                         WorkspaceArena& work, mistral5::PagedKVCacheView kv,
                         LinearAttentionStatePool& state, mistral5::RoundState& io,
                         Tensor& prefill_hidden, std::uint32_t prefill_chunk,
                         std::uint32_t text_kv_base, mistral5::PagedKVCacheView mtp_kv,
                         const DecoderState* decoder, const TpExecution* tp)
    : ctx_(ctx), parameters_(parameters), config_(parameters.model.config().text), work_(work),
      kv_(kv), mtp_kv_(mtp_kv), decoder_(decoder), state_(state), io_(io),
      prefill_hidden_(prefill_hidden), prefill_chunk_(prefill_chunk), text_kv_base_(text_kv_base),
      tp_(tp) {
    if (tp_ != nullptr) {
        if (!tp_->complete() || tp_->execution->dev[0]->device != ctx_.device) {
            throw std::invalid_argument("tensor-parallel Mistral 5 Text call is incomplete");
        }
        shard_config_ = shard_text_config(config_, kTensorParallelWidth);
    }
}

TextContext::~TextContext() = default;

void TextContext::set_linear_state_slots(std::int32_t source_slot, std::int32_t destination_slot) {
    if (source_slot < 0 || destination_slot < 0 || source_slot >= state_.slot_count() ||
        destination_slot >= state_.slot_count()) {
        throw std::out_of_range("Mistral 5 GDP state slot is out of range");
    }
    linear_state_source_slot_      = source_slot;
    linear_state_destination_slot_ = destination_slot;
}

void TextContext::set_gdn_state_action(GdnStateAction action,
                                       const GdnReplayRecords* replay_records) {
    if ((action == GdnStateAction::RecordForReplay) != (replay_records != nullptr)) {
        throw std::invalid_argument("GDP replay records match the record action only");
    }
    gdn_state_action_ = action;
    replay_records_   = replay_records;
}

bool TextContext::mtp_enabled() const noexcept {
    return parameters_.mtp.has_value() && decoder_ != nullptr && decoder_->mtp_cache() != nullptr;
}

const ProgramParameters& TextContext::rank_parameters(int rank) const noexcept {
    return rank == 0 ? parameters_ : *tp_->parameters;
}

WorkspaceArena& TextContext::rank_work(int rank) const noexcept {
    return rank == 0 ? work_ : *tp_->work;
}

cudaStream_t TextContext::rank_stream(int rank) const noexcept {
    return rank == 0 ? ctx_.stream : tp_->execution->dev[1]->stream;
}

int TextContext::rank_device(int rank) const noexcept {
    return rank == 0 ? ctx_.device : tp_->execution->dev[1]->device;
}

DeviceExecutionView TextContext::rank_execution_view(int rank) const noexcept {
    return rank == 0 ? ctx_.execution_view() : tp_->execution->dev[1]->execution_view();
}

LinearAttentionStatePool& TextContext::rank_state(int rank) const noexcept {
    return rank == 0 ? state_ : *tp_->linear_attention;
}

const DecoderState& TextContext::rank_decoder(int rank, const char* call) const {
    const DecoderState* decoder = rank == 0 ? decoder_ : tp_->decoder;
    if (decoder == nullptr) {
        throw std::logic_error(std::string("Mistral 5 ") + call + " has no decoder state");
    }
    return *decoder;
}

const GdnReplayRecords& TextContext::rank_replay_records(int rank) const {
    const GdnReplayRecords* records = rank == 0 ? replay_records_ : tp_->replay_records;
    if (records == nullptr) {
        throw std::logic_error("Mistral 5 verification has no ReplaySSM records");
    }
    return *records;
}

const MtpParameters& TextContext::rank_mtp(int rank, const char* call) const {
    const Parameters& p = rank_parameters(rank);
    if (!p.mtp || rank_decoder(rank, call).mtp_cache() == nullptr) {
        throw std::logic_error(std::string("Mistral 5 ") + call +
                               " requires the MTP layer and its pool");
    }
    return *p.mtp;
}

void TextContext::reset_arenas() {
    work_.reset();
    if (routed_ != nullptr) { routed_->work().reset(); }
    if (tp2()) {
        tp_->work->reset();
        if (tp_->routed != nullptr) { tp_->routed->work().reset(); }
    }
}

ForwardRank<WorkspaceArena> TextContext::forward_rank(int rank, const ForwardColumns& columns,
                                                      const ForwardState& state) const {
    ForwardRank<WorkspaceArena> out;
    out.config     = tp2() ? &*shard_config_ : &config_;
    out.parameters = &rank_parameters(rank);
    out.work       = &rank_work(rank);
    out.stream     = rank_stream(rank);
    out.execution  = rank_execution_view(rank);
    out.device     = tp2() ? rank_device(rank) : 0;
    out.columns    = columns;
    out.state      = state;
    if (const RankExperts* experts = rank == 0 ? experts_ : tp_->experts) {
        out.state.experts      = experts->backend;
        out.state.expert_banks = experts->banks;
    }
    // Both ranks run the same form: two streams only when each has its routed lane.
    RoutedLane* lane = rank == 0 ? routed_ : tp_->routed;
    if (routed_ != nullptr && (!tp2() || tp_->routed != nullptr)) {
        out.routed      = lane->stream();
        out.routed_work = &lane->work();
    }
    return out;
}

ForwardCollectives TextContext::collectives() const noexcept {
    return tp2() ? ForwardCollectives{tp_->execution, tp_->events} : ForwardCollectives{};
}

void TextContext::copy_to_rank1(const Tensor& source, const Tensor& destination) {
    const ops::PeerEvents& events = *tp_->events;
    CUDA_CHECK(cudaEventRecord(events.inputs_ready(0), ctx_.stream));
    const ScopedCurrentDevice rank1(rank_device(1));
    CUDA_CHECK(cudaStreamWaitEvent(rank_stream(1), events.inputs_ready(0), 0));
    if (ops::HostExchange* exchange = ops::eager_exchange(*tp_->execution, events)) {
        exchange->copy(0, source.data, destination.data, source.bytes(), *tp_->execution, events);
        // Rank 0's next exchange refills its host buffer: only once rank 1 has read this copy.
        ScopedCurrentDevice::select(rank_device(1));
        CUDA_CHECK(cudaEventRecord(events.pull_done(1), rank_stream(1)));
        ScopedCurrentDevice::select(ctx_.device);
        CUDA_CHECK(cudaStreamWaitEvent(ctx_.stream, events.pull_done(1), 0));
        return;
    }
    CUDA_CHECK(::ninfer::memcpy_device_async(destination.data, source.data, source.bytes(),
                                             rank_stream(1)));
}

TextContext::RankTensors TextContext::rank_ids(const Tensor& ids) {
    RankTensors out{ids, Tensor{}};
    if (!tp2()) { return out; }
    out[1] = tp_->work->alloc(DType::I32, {static_cast<std::int32_t>(ids.numel())});
    copy_to_rank1(ids, out[1]);
    return out;
}

// ---- Output head ------------------------------------------------------------------------------

void output_logits_split_rank0(const std::array<Tensor, 2>& x,
                               const std::array<const LinearParameters*, 2>& head, Tensor& logits,
                               const std::array<WorkspaceArena*, 2>& work,
                               const ExecutionContext& execution, const ops::PeerEvents& events) {
    const std::int32_t columns = x[0].ne[1];
    const std::int32_t rows0   = head[0]->weight.n;
    const std::int32_t rows1   = head[1]->weight.n;
    if (logits.dtype != DType::BF16 || logits.ne[0] != rows0 + rows1 || logits.ne[1] != columns ||
        !logits.is_contiguous()) {
        throw std::invalid_argument("tensor-parallel logits do not match the vocabulary");
    }
    const DeviceContext& rank0 = *execution.dev[0];
    const DeviceContext& rank1 = *execution.dev[1];
    const RankScopes scopes(work);
    std::array<Tensor, 2> partial;
    Tensor staging;
    {
        const ScopedCurrentDevice restore;
        for (std::size_t r = 0; r < 2; ++r) {
            const DeviceContext& owner = *execution.dev[r];
            ScopedCurrentDevice::select(owner.device);
            partial[r] = work[r]->alloc(DType::BF16, {head[r]->weight.n, columns});
            if (r == 0) { staging = work[0]->alloc(DType::BF16, {rows1, columns}); }
            auto scope = work[r]->scope();
            ops::linear(x[r], head[r]->weight, partial[r], head[r]->policy, *work[r], owner.stream);
        }
    }
    const std::size_t bytes1 =
        static_cast<std::size_t>(rows1) * sizeof(std::uint16_t) * static_cast<std::size_t>(columns);
    const ScopedCurrentDevice restore;
    ScopedCurrentDevice::select(rank1.device);
    CUDA_CHECK(cudaEventRecord(events.inputs_ready(1), rank1.stream));
    ScopedCurrentDevice::select(rank0.device);
    CUDA_CHECK(cudaStreamWaitEvent(rank0.stream, events.inputs_ready(1), 0));
    // One cross-device transfer: a D2D copy over UVA (capturable with and without peer access),
    // or eagerly through the pinned HostExchange when one is attached.
    if (ops::HostExchange* exchange = ops::eager_exchange(execution, events)) {
        exchange->copy(1, partial[1].data, staging.data, bytes1, execution, events);
        ScopedCurrentDevice::select(rank0.device);
    } else {
        CUDA_CHECK(
            ::ninfer::memcpy_device_async(staging.data, partial[1].data, bytes1, rank0.stream));
    }
    CUDA_CHECK(cudaEventRecord(events.pull_done(0), rank0.stream));
    Tensor gathered = logits;
    ops::detail::concat_rows_bf16_launch(partial[0], staging, gathered, rank0.stream);
    // Rank 1 reuses its partial only after rank 0's pull.
    ScopedCurrentDevice::select(rank1.device);
    CUDA_CHECK(cudaStreamWaitEvent(rank1.stream, events.pull_done(0), 0));
}

Tensor TextContext::head_logits(const RankTensors& x, Tensor& logits) {
    const auto& rank = io_.head_screen->rank;
    return block_logits(x, logits, rank[0].weight, tp2() ? &rank[1].weight : nullptr);
}

Tensor TextContext::block_logits(const RankTensors& x, Tensor& logits, const ops::SplitBf16& first,
                                 const ops::SplitBf16* second) {
    const std::int32_t columns = x[0].ne[1];
    const std::int32_t rows0   = first.n;
    const std::int32_t rows1   = second != nullptr ? second->n : 0;
    Tensor f32                 = work_.alloc(DType::FP32, {rows0 + rows1, columns});
    if (second == nullptr) {
        ops::head_f32(first, x[0], f32, ctx_.stream);
        ops::convert_f32_to_bf16(f32, logits, ctx_.stream);
        return f32;
    }
    if (!tp2()) {
        // Both blocks on this device: one column writes them back to back, wider calls
        // interleave two partials column by column.
        if (columns == 1) {
            Tensor upper(f32.data, DType::FP32, {rows0, 1});
            Tensor lower(static_cast<float*>(f32.data) + rows0, DType::FP32, {rows1, 1});
            ops::head_f32(first, x[0], upper, ctx_.stream);
            ops::head_f32(*second, x[0], lower, ctx_.stream);
        } else {
            Tensor upper = work_.alloc(DType::FP32, {rows0, columns});
            Tensor lower = work_.alloc(DType::FP32, {rows1, columns});
            ops::head_f32(first, x[0], upper, ctx_.stream);
            ops::head_f32(*second, x[0], lower, ctx_.stream);
            ops::concat_rows_f32(upper, lower, f32, ctx_.stream);
        }
        ops::convert_f32_to_bf16(f32, logits, ctx_.stream);
        return f32;
    }
    // Vocabulary split: each rank its rows in FP32, rank 0 pulls rank 1's block (one copy) and
    // interleaves both column by column (one kernel: graph-updatable).
    const ExecutionContext& exec  = *tp_->execution;
    const ops::PeerEvents& events = *tp_->events;
    const RankScopes scopes({&work_, tp_->work});
    std::array<Tensor, 2> partial{work_.alloc(DType::FP32, {rows0, columns}),
                                  tp_->work->alloc(DType::FP32, {rows1, columns})};
    Tensor staging = work_.alloc(DType::FP32, {rows1, columns});
    {
        const ScopedCurrentDevice restore;
        for (int rank = 0; rank < kTensorParallelWidth; ++rank) {
            const auto r = static_cast<std::size_t>(rank);
            ScopedCurrentDevice::select(rank_device(rank));
            ops::head_f32(rank == 0 ? first : *second, x[r], partial[r], rank_stream(rank));
        }
    }
    const std::size_t bytes1 =
        static_cast<std::size_t>(rows1) * sizeof(float) * static_cast<std::size_t>(columns);
    const ScopedCurrentDevice restore;
    ScopedCurrentDevice::select(rank_device(1));
    CUDA_CHECK(cudaEventRecord(events.inputs_ready(1), rank_stream(1)));
    ScopedCurrentDevice::select(rank_device(0));
    CUDA_CHECK(cudaStreamWaitEvent(ctx_.stream, events.inputs_ready(1), 0));
    if (ops::HostExchange* exchange = ops::eager_exchange(exec, events)) {
        exchange->copy(1, partial[1].data, staging.data, bytes1, exec, events);
        ScopedCurrentDevice::select(rank_device(0));
    } else {
        CUDA_CHECK(
            ::ninfer::memcpy_device_async(staging.data, partial[1].data, bytes1, ctx_.stream));
    }
    CUDA_CHECK(cudaEventRecord(events.pull_done(0), ctx_.stream));
    ops::concat_rows_f32(partial[0], staging, f32, ctx_.stream);
    ops::convert_f32_to_bf16(f32, logits, ctx_.stream);
    // Rank 1 reuses its partial only after rank 0's pull.
    ScopedCurrentDevice::select(rank_device(1));
    CUDA_CHECK(cudaStreamWaitEvent(rank_stream(1), events.pull_done(0), 0));
    return f32;
}

Tensor TextContext::leading_logits(const RankTensors& x, const ops::HeadScreen& first,
                                   const ops::HeadScreen* second, ops::HeadLeading leading,
                                   const std::int32_t* every) {
    const std::int32_t columns = x[0].ne[1];
    const std::int32_t rows0   = first.weight.n;
    const std::int32_t rows1   = second != nullptr ? second->weight.n : 0;
    const std::int32_t rows    = rows0 + rows1;
    Tensor f32                 = work_.alloc(DType::FP32, {rows, columns});
    auto* const out            = static_cast<float*>(f32.data);
    const auto score = [&](int rank, const ops::HeadScreen& block, float* to, std::int64_t stride) {
        void* const workspace =
            rank_work(rank)
                .alloc_bytes(ops::head_screen_workspace_bytes(block.weight.n, columns))
                .data;
        ops::head_f32_screened(block, x[static_cast<std::size_t>(rank)], leading, to, stride,
                               workspace, every, rank_stream(rank));
        return workspace;
    };
    const RankScopes scopes({&work_, tp2() ? tp_->work : nullptr});
    if (second == nullptr || !tp2()) {
        (void)score(0, first, out, rows);
        if (second != nullptr) { (void)score(0, *second, out + rows0, rows); }
        return f32;
    }
    // Rank 1 lists its rows in pinned memory; rank 0 spreads them over its half of -inf.
    const ops::PeerEvents& events = *tp_->events;
    void* const exchange          = io_.head_screen->exchange;
    const ScopedCurrentDevice restore;
    ScopedCurrentDevice::select(rank_device(0));
    (void)score(0, first, out, rows);
    ops::head_screen_clear(out + rows0, rows, rows1, columns, ctx_.stream);
    ScopedCurrentDevice::select(rank_device(1));
    const Tensor partial        = tp_->work->alloc(DType::FP32, {rows1, columns});
    const void* const workspace = score(1, *second, static_cast<float*>(partial.data), rows1);
    ops::head_screen_publish(partial, workspace, exchange, rank_stream(1));
    CUDA_CHECK(cudaEventRecord(events.inputs_ready(1), rank_stream(1)));
    ScopedCurrentDevice::select(rank_device(0));
    CUDA_CHECK(cudaStreamWaitEvent(ctx_.stream, events.inputs_ready(1), 0));
    ops::head_screen_merge(exchange, out + rows0, rows, rows1, columns, ctx_.stream);
    CUDA_CHECK(cudaEventRecord(events.pull_done(0), ctx_.stream));
    // Rank 1 reuses the exchange only after rank 0 has read it.
    ScopedCurrentDevice::select(rank_device(1));
    CUDA_CHECK(cudaStreamWaitEvent(rank_stream(1), events.pull_done(0), 0));
    return f32;
}

Tensor TextContext::round_logits(const RankTensors& x, Tensor& logits) {
    const HeadScreenView& head = *io_.head_screen;
    if (x[0].ne[1] > head.columns) { return head_logits(x, logits); }
    Tensor f32 = leading_logits(x, head.rank[0], tp2() ? &head.rank[1] : nullptr,
                                ops::HeadLeading::Sampled, head.every);
    ops::convert_f32_to_bf16(f32, logits, ctx_.stream);
    return f32;
}

void TextContext::sample_logits(const Tensor& logits, const Tensor& logits_f32,
                                const SampleRequest& sample) {
    const auto vocabulary = dimension(config_.vocab_size);
    if (sample.out == nullptr) { throw std::logic_error("Mistral 5 sampling has no output"); }
    if (sample.configs != nullptr) {
        if (sample.positions == nullptr) {
            throw std::logic_error("Mistral 5 sampling needs the logical positions");
        }
        auto scope = work_.scope();
        ops::sample(logits, *sample.out, vocabulary, sample.configs, *sample.positions,
                    sample.purpose, work_, ctx_.stream);
    }
    ops::greedy_argmax_f32(logits_f32, sample.configs, vocabulary, *sample.out, ctx_.stream);
}

void TextContext::propose(const RankTensors& hidden, Tensor& logits, Tensor& draft_tokens,
                          Tensor* draft_logprobs) {
    const std::int32_t B = hidden[0].ne[1];
    // The shortlist's rows, or the whole head's; the proposal logits buffer holds the BF16 copy
    // [rows, B] that the log-probabilities need.
    const DraftShortlistHead* const draft = io_.draft_shortlist;
    const HeadScreenView& head            = *io_.head_screen;
    const ops::HeadScreen& first          = draft != nullptr ? draft->first : head.rank[0];
    const ops::HeadScreen* second         = tp2() ? &head.rank[1] : nullptr;
    if (draft != nullptr) { second = draft->second_rows > 0 ? &draft->second : nullptr; }
    const std::int32_t rows = first.weight.n + (second != nullptr ? second->weight.n : 0);
    auto scope              = work_.scope();
    if (draft_logprobs == nullptr) {
        const Tensor f32 = leading_logits(hidden, first, second, ops::HeadLeading::Argmax, nullptr);
        ops::greedy_argmax_f32(f32, nullptr, rows, draft_tokens, ctx_.stream);
    } else {
        if (logits.dtype != DType::BF16 || !logits.is_contiguous() ||
            static_cast<std::int64_t>(logits.numel()) < static_cast<std::int64_t>(rows) * B) {
            throw std::invalid_argument("Mistral 5 proposal: proposal logits too small");
        }
        Tensor window(logits.data, DType::BF16, {rows, B});
        const Tensor f32 = block_logits(hidden, window, first.weight,
                                        second != nullptr ? &second->weight : nullptr);
        ops::greedy_argmax_f32(f32, nullptr, rows, draft_tokens, ctx_.stream);
        ops::target_logprobs(window, draft_tokens, rows, *draft_logprobs, ctx_.stream);
    }
    if (draft != nullptr) {
        ops::proposal_remap_token_ids(draft_tokens, draft->token_ids, rows, ctx_.stream);
    }
}

void TextContext::logits_from_hidden(const Tensor& hidden, const Tensor* peer_hidden,
                                     Tensor& logits, const SampleRequest* sample) {
    const std::int32_t H = dimension(config_.hidden_size);
    require_shape(hidden, DType::BF16, {H, 1}, "retained hidden");
    const ScopedCurrentDevice device(ctx_.device);
    const RankScopes scopes({&work_, tp2() ? tp_->work : nullptr});
    RankTensors x{hidden, Tensor{}};
    if (tp2()) {
        if (peer_hidden != nullptr) {
            x[1] = *peer_hidden;
        } else {
            x[1] = tp_->work->alloc(DType::BF16, {H, 1});
            copy_to_rank1(hidden, x[1]);
        }
    }
    const Tensor f32 = head_logits(x, logits);
    if (sample != nullptr) { sample_logits(logits, f32, *sample); }
}

// ---- Prefill ------------------------------------------------------------------------------------

PrefillChunkResult TextContext::prefill_chunk(std::span<const int> full_ids, std::uint32_t begin,
                                              std::uint32_t nominal_length, bool finalize_at_end,
                                              vision::PrefillSession* vision) {
    if (begin >= full_ids.size() || nominal_length == 0 ||
        nominal_length > full_ids.size() - begin || begin != text_kv_base_) {
        throw std::invalid_argument("Mistral 5 prefill chunk is outside the prompt");
    }
    runtime::ExecutionTimingRecorder timing;
    if (static_cast<std::uint64_t>(begin) + nominal_length >
        static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("Mistral 5 prefill position exceeds int32");
    }
    if (!kv_.valid()) { throw std::logic_error("Mistral 5 prefill has no KV row"); }
    const int ranks = width();
    std::optional<ScopedCurrentDevice> device;
    if (ranks == 2) { device.emplace(ctx_.device); }
    cudaStream_t s               = ctx_.stream;
    const auto T                 = static_cast<std::int64_t>(nominal_length);
    const int base_i             = static_cast<int>(begin);
    const std::int64_t split_abs = prefill_split_frontier_;
    const bool has_split         = split_abs > base_i && split_abs <= base_i + T;
    const int split_rel          = has_split ? static_cast<int>(split_abs - base_i) : -1;
    int len                      = static_cast<int>(std::min<std::int64_t>(prefill_chunk_, T));
    if (split_rel > 0 && len > split_rel) { len = split_rel; }
    // Chunks wider than the Program's arenas run on the workspace the offload backend lends, as
    // wide as it can lend now; a backend that lends nothing keeps them at the arenas' width.
    M5RoutedExperts* const experts0 = experts_ != nullptr ? experts_->backend : nullptr;
    const PromptWorkspacePlan* const lend_plan =
        experts_ != nullptr && experts_->prompt != nullptr && experts_->prompt->base_chunk > 0
            ? experts_->prompt
            : nullptr;
    if (experts0 != nullptr) { len = std::min(len, experts0->prompt_chunk_columns()); }
    // With images: the chunk ends before the next image's rows and its image is encoded (once)
    // into each rank's handoff before the chunk runs.
    std::optional<vision::Chunk> image;
    if (vision != nullptr) {
        const int requested = len;
        image               = vision->prepare_chunk(begin, static_cast<std::uint32_t>(len));
        len                 = image->length;
        // The MTP layer's column before an image reads the image's first row (shifted
        // embeddings): a chunk cut before an item's span ends one column earlier, so that column
        // runs in the item's own chunk. Only a chunk the session cut (not one that ends there for
        // a split or the step's end); a one-column chunk (an item's span right after another's)
        // keeps the token embedding there.
        const bool mtp_prompt = mtp_enabled() && io_.mtp.has_value() && mtp_kv_.valid();
        if (mtp_prompt && len > 1 && len < requested &&
            vision->use_begins_at(begin + static_cast<std::uint32_t>(len))) {
            --len;
        }
    }
    const bool lends = lend_plan != nullptr && experts0 != nullptr &&
                       experts0->prompt_arena_columns() <= lend_plan->base_chunk;
    if (lend_plan != nullptr && !lends) { len = std::min(len, lend_plan->base_chunk); }

    // Rewrite frontiers: a chunk whose end only its width decides ends on the last frontier
    // inside it, so every GDP piece (between frontiers, or from a frontier to a width cap) is the
    // one a chunk starting at that frontier computes; the recurrence restarts at the frontiers
    // inside the chunk. The prompt's end and a split frontier stay where they are.
    struct Chunk {
        std::int32_t begin = 0;
        std::int32_t len   = 0;
        std::vector<std::int32_t> gdp_restarts;
        bool on_frontier = false; // it ends on a rewrite frontier
    };

    const auto cut = [&](std::int32_t first, std::int32_t columns) {
        Chunk chunk{.begin = first, .len = columns};
        const auto end = static_cast<std::uint32_t>(first + columns);
        const auto first_it =
            std::upper_bound(prefill_rewrite_frontiers_.begin(), prefill_rewrite_frontiers_.end(),
                             static_cast<std::uint32_t>(first));
        const auto last_it =
            std::lower_bound(first_it, prefill_rewrite_frontiers_.end(), end); // first >= end
        const bool ends_on_frontier =
            last_it != prefill_rewrite_frontiers_.end() && *last_it == end;
        const bool hard_end =
            end == full_ids.size() || (has_split && split_abs == end) || ends_on_frontier;
        chunk.on_frontier = ends_on_frontier;
        auto inside_end   = last_it;
        if (!hard_end && first_it != last_it) {
            chunk.len =
                static_cast<std::int32_t>(*(last_it - 1) - static_cast<std::uint32_t>(first));
            chunk.on_frontier = true;
            inside_end        = last_it - 1; // the new end is a frontier, not a restart
        }
        for (auto it = first_it; it != inside_end; ++it) {
            chunk.gdp_restarts.push_back(
                static_cast<std::int32_t>(*it - static_cast<std::uint32_t>(first)));
        }
        return chunk;
    };
    std::vector<Chunk> chunks{cut(base_i, len)};
    len                   = chunks[0].len;
    const bool lent_arena = lends && chunks[0].len > lend_plan->base_chunk;
    // The chunks after it that join its pass: the ones the next calls would run (but for a
    // widened rest), as long as the backend holds one more and they are wide enough to share a
    // layer's experts.
    if (lent_arena && vision == nullptr && taps_ == nullptr) {
        const std::int32_t widest =
            std::min(static_cast<std::int32_t>(prefill_chunk_), experts0->prompt_chunk_columns());
        const std::int32_t most    = experts0->prompt_pass_chunks(widest);
        const std::int64_t nominal = base_i + T;
        const std::int64_t segment = split_abs > base_i
                                         ? std::min<std::int64_t>(split_abs, full_ids.size())
                                         : static_cast<std::int64_t>(full_ids.size());
        // A rest too narrow to join the pass would stream every layer's experts for itself: where
        // the prompt or its split frontier ends in this step, the chunk before the rest hands it
        // the columns it lacks. Not where that chunk would leave the pass itself, or where a
        // rewrite frontier shortens it so far that the rest no longer fits one chunk.
        const auto widen_rest = [&] {
            const Chunk& last       = chunks.back();
            const std::int64_t left = segment - (last.begin + last.len);
            if (nominal < segment || left <= 0 || left >= kM5StreamAheadColumns) { return; }
            constexpr std::int32_t kGranule = 128;
            const std::int32_t least =
                chunks.size() == 1 ? std::max(kM5StreamAheadColumns,
                                              static_cast<std::int32_t>(lend_plan->base_chunk) + 1)
                                   : kM5StreamAheadColumns;
            const std::int32_t columns =
                (last.len + static_cast<std::int32_t>(left) - kM5StreamAheadColumns) / kGranule *
                kGranule;
            if (columns < least) { return; }
            Chunk shorter = cut(last.begin, columns);
            if (shorter.len < least || last.len + left - shorter.len > widest) { return; }
            chunks.back() = std::move(shorter);
        };
        while (static_cast<std::int32_t>(chunks.size()) < most) {
            widen_rest();
            const Chunk& last       = chunks.back();
            const std::int64_t next = last.begin + last.len;
            const std::int64_t left = std::min(nominal, segment) - next;
            // After a chunk that ended on a rewrite frontier the caller starts a new nominal
            // length: a chunk this one would cut short waits for it.
            if (last.len < kM5StreamAheadColumns || left < kM5StreamAheadColumns ||
                (last.on_frontier && left < std::min<std::int64_t>(widest, segment - next))) {
                break;
            }
            Chunk more = cut(static_cast<std::int32_t>(next),
                             static_cast<std::int32_t>(std::min<std::int64_t>(widest, left)));
            if (more.len < kM5StreamAheadColumns) { break; }
            chunks.push_back(std::move(more));
        }
        len = chunks[0].len;
    }
    const std::int32_t end_i = chunks.back().begin + chunks.back().len;
    if (experts0 != nullptr) {
        std::vector<std::int32_t> widths;
        widths.reserve(chunks.size());
        for (const Chunk& chunk : chunks) { widths.push_back(chunk.len); }
        experts0->prepare_pass(widths, base_i, static_cast<std::int64_t>(full_ids.size()));
    }
    const bool is_last            = finalize_at_end && end_i == base_i + T;
    const bool prepare_mtp_prompt = mtp_enabled() && io_.mtp.has_value() && mtp_kv_.valid();
    if (prepare_mtp_prompt &&
        mtp_proposal_extent_ > static_cast<std::uint32_t>(io_.mtp->draft_tokens.ne[0])) {
        throw std::logic_error("Mistral 5 MTP prefill exceeds the draft window");
    }
    nvtx::ScopedRange chunk_range(nvtx::Name::PrefillChunk, nvtx::Category::Prefill,
                                  static_cast<std::uint64_t>(end_i - base_i));
    reset_arenas();
    // Each rank's main and routed arenas, on the lent workspace for a wide chunk.
    std::array<ArenaLoan, 4> loans;
    // One expert window per call, with its chunks' MTP prompt calls.
    ExpertWindow window({experts_, tp2() ? tp_->experts : nullptr},
                        {ctx_.stream, tp2() ? rank_stream(1) : nullptr},
                        {ctx_.device, tp2() ? rank_device(1) : 0}, M5Window::Prompt);
    if (lent_arena) {
        const std::int32_t widest =
            std::max_element(chunks.begin(), chunks.end(), [](const Chunk& a, const Chunk& b) {
                return a.len < b.len;
            })->len;
        const PromptWorkspacePlan::Step* step = lend_plan->step(widest);
        if (step == nullptr) {
            throw std::logic_error("Mistral 5 prompt chunk is wider than its planned workspace");
        }
        const std::size_t step_bytes = step->bytes + (chunks.size() - 1) * step->pass_chunk_bytes;
        // The compute streams wait for the lend; each routed stream starts its chunk after its
        // compute stream (shortcut_ready).
        const std::array<cudaStream_t, 2> streams{ctx_.stream, tp2() ? rank_stream(1) : nullptr};
        const auto spans = experts0->prompt_workspace(
            std::span<const cudaStream_t>(streams.data(), static_cast<std::size_t>(ranks)));
        const bool two_streams       = routed_ != nullptr && (!tp2() || tp_->routed != nullptr);
        constexpr std::size_t kAlign = 4096;
        const std::size_t routed_bytes =
            two_streams ? (step->routed_bytes + kAlign - 1) / kAlign * kAlign : 0;
        for (int rank = 0; rank < ranks; ++rank) {
            const auto r          = static_cast<std::size_t>(rank);
            const DeviceSpan span = spans[r];
            if (span.data == nullptr || span.bytes < step_bytes || span.bytes <= routed_bytes) {
                throw std::logic_error("Mistral 5 lent prompt workspace is smaller than its plan");
            }
            auto* base = static_cast<std::byte*>(span.data);
            if (two_streams) {
                RoutedLane* lane = rank == 0 ? routed_ : tp_->routed;
                loans[2 * r + 1].lend(lane->work(), DeviceSpan{base, routed_bytes});
            }
            loans[2 * r].lend(rank_work(rank),
                              DeviceSpan{base + routed_bytes, span.bytes - routed_bytes});
        }
    }
    const std::int32_t H = dimension(config_.hidden_size);

    // Each chunk's operands. The GDP state of a prefill chunk advances from the source slot into
    // the destination slot (the Program's StateImage slots), a later chunk of the pass on the
    // destination in place; the convolution reads the slots as selectors.
    struct Operands {
        RankTensors ids, positions, xf, source_slots, destination_slots;
        std::int32_t source = 0;
    };

    std::vector<Operands> operands(chunks.size());
    for (std::size_t i = 0; i < chunks.size(); ++i) {
        const Chunk& chunk = chunks[i];
        Operands& o        = operands[i];
        o.source           = i == 0 ? linear_state_source_slot_ : linear_state_destination_slot_;
        for (int rank = 0; rank < ranks; ++rank) {
            const auto r = static_cast<std::size_t>(rank);
            std::optional<ScopedCurrentDevice> current;
            if (ranks == 2) { current.emplace(rank_device(rank)); }
            WorkspaceArena& arena = rank_work(rank);
            o.ids[r]              = arena.alloc(DType::I32, {chunk.len});
            CUDA_CHECK(cudaMemcpyAsync(o.ids[r].data, full_ids.data() + chunk.begin,
                                       o.ids[r].bytes(), cudaMemcpyHostToDevice,
                                       rank_stream(rank)));
            o.positions[r] = arena.alloc(DType::I32, {chunk.len});
            ops::fill_i32_positions(o.positions[r], chunk.begin, rank_stream(rank));
            const Tensor& carried = rank == 0 ? prefill_hidden_ : tp_->prefill_hidden;
            // The chunks of a pass keep theirs until the pass ends: only a chunk alone takes the
            // carried columns.
            o.xf[r] = chunks.size() == 1 && carried.data != nullptr && chunk.len <= carried.ne[1]
                          ? carried.slice(1, 0, chunk.len)
                          : arena.alloc(DType::BF16, {H, chunk.len});
            o.source_slots[r]      = arena.alloc(DType::I32, {1});
            o.destination_slots[r] = arena.alloc(DType::I32, {1});
            ops::set_i32_scalar(o.source_slots[r], o.source, rank_stream(rank));
            ops::set_i32_scalar(o.destination_slots[r], linear_state_destination_slot_,
                                rank_stream(rank));
        }
    }
    // The chunk's image columns (chunk-relative) and their merged embeddings on each rank.
    RankTensors image_rows, image_columns;
    bool has_image = false;
    if (image && image->item) {
        const std::span<const std::int32_t> scatter = image->token_positions;
        const auto first = std::lower_bound(scatter.begin(), scatter.end(), base_i);
        const auto last  = std::lower_bound(first, scatter.end(), base_i + len);
        if (first != last) {
            has_image = true;
            std::vector<std::int32_t> columns;
            columns.reserve(static_cast<std::size_t>(last - first));
            for (auto it = first; it != last; ++it) { columns.push_back(*it - base_i); }
            const auto merged_begin = static_cast<std::int32_t>(first - scatter.begin());
            const auto count        = static_cast<std::int32_t>(columns.size());
            for (int rank = 0; rank < ranks; ++rank) {
                const auto r = static_cast<std::size_t>(rank);
                std::optional<ScopedCurrentDevice> current;
                if (ranks == 2) { current.emplace(rank_device(rank)); }
                image_columns[r] = rank_work(rank).alloc(DType::I32, {count});
                CUDA_CHECK(cudaMemcpyAsync(image_columns[r].data, columns.data(),
                                           image_columns[r].bytes(), cudaMemcpyHostToDevice,
                                           rank_stream(rank)));
                const Tensor& merged = rank == 0 ? image->embeddings : image->peer_embeddings;
                image_rows[r]        = merged.slice(1, merged_begin, count);
            }
        }
    }
    std::vector<PassChunk> pass(chunks.size());
    {
        std::array<ForwardRank<WorkspaceArena>, 2> rank_ops;
        for (std::size_t i = 0; i < chunks.size(); ++i) {
            const Chunk& chunk = chunks[i];
            Operands& o        = operands[i];
            pass[i].ids        = o.ids;
            pass[i].x_final    = o.xf;
            for (int rank = 0; rank < ranks; ++rank) {
                const auto r            = static_cast<std::size_t>(rank);
                ForwardColumns& columns = pass[i].columns[r];
                columns.width           = chunk.len;
                columns.batch           = 1;
                columns.cache_positions = &o.positions[r];
                columns.table_rows  = rank == 0 ? &io_.text_kv_table_row : &tp_->text_kv_table_row;
                columns.max_visible = static_cast<std::uint32_t>(chunk.begin + chunk.len);
                columns.prefill     = true;
                columns.source_slot = o.source;
                columns.destination_slot  = linear_state_destination_slot_;
                columns.source_slots      = &o.source_slots[r];
                columns.destination_slots = &o.destination_slots[r];
                columns.first_position    = chunk.begin;
                columns.gdp_restarts      = chunk.gdp_restarts;
                if (has_image) {
                    columns.image_rows    = &image_rows[r];
                    columns.image_columns = &image_columns[r];
                }
            }
        }
        for (int rank = 0; rank < ranks; ++rank) {
            const auto r = static_cast<std::size_t>(rank);
            rank_ops[r]  = forward_rank(rank, pass[0].columns[r],
                                        {.kv     = &rank_decoder(rank, "prefill"),
                                         .linear = &rank_state(rank),
                                         .taps   = rank == 0 ? taps_ : nullptr});
        }
        Forward<WorkspaceArena> forward(config_, rank_ops, ranks, collectives(), len, len);
        if (pass.size() == 1) {
            forward.run(pass[0].ids, pass[0].x_final);
        } else {
            forward.run_pass(pass);
        }
    }
    // The last chunk's x_final and columns.
    const RankTensors& xf  = operands.back().xf;
    const std::int32_t end = chunks.back().len;
    if (is_last) {
        // The prompt's first token from its last column.
        const RankScopes head_scope({&work_, tp2() ? tp_->work : nullptr});
        RankTensors last;
        for (int rank = 0; rank < ranks; ++rank) {
            const auto r = static_cast<std::size_t>(rank);
            last[r]      = xf[r].slice(1, end - 1, 1);
        }
        Tensor logits    = io_.logits.slice(1, 0, 1);
        const Tensor f32 = head_logits(last, logits);
        ops::set_i32_scalar(io_.pos, base_i + static_cast<int>(T), s);
        const SampleRequest first{.configs   = sampling_config_,
                                  .positions = &io_.pos,
                                  .purpose   = ops::kSamplePurposePrefill,
                                  .out       = &io_.token};
        sample_logits(logits, f32, first);
    }
    if (prepare_mtp_prompt) {
        for (std::size_t i = 0; i < chunks.size(); ++i) {
            mtp_prompt_chunk(full_ids, static_cast<std::uint32_t>(chunks[i].begin), chunks[i].len,
                             is_last && i + 1 == chunks.size(), operands[i].xf,
                             operands[i].positions, image ? &*image : nullptr);
        }
    }
    // The last column: the split checkpoint and the Program's carried hidden.
    if (has_split && end_i == split_abs && rewrite_checkpoint_hidden_output_ != nullptr) {
        const Tensor checkpoint = xf[0].slice(1, end - 1, 1);
        CUDA_CHECK(::ninfer::memcpy_device_async(rewrite_checkpoint_hidden_output_->data,
                                                 checkpoint.data, checkpoint.bytes(), s));
        if (ranks == 2 && peer_rewrite_checkpoint_hidden_output_ != nullptr) {
            const Tensor peer = xf[1].slice(1, end - 1, 1);
            const ScopedCurrentDevice rank1(rank_device(1));
            CUDA_CHECK(::ninfer::memcpy_device_async(peer_rewrite_checkpoint_hidden_output_->data,
                                                     peer.data, peer.bytes(), rank_stream(1)));
        }
    }
    for (int rank = 0; rank < ranks; ++rank) {
        const auto r          = static_cast<std::size_t>(rank);
        const Tensor& carried = rank == 0 ? prefill_hidden_ : tp_->prefill_hidden;
        if (carried.data == nullptr || xf[r].data == carried.data) { continue; }
        std::optional<ScopedCurrentDevice> current;
        if (ranks == 2) { current.emplace(rank_device(rank)); }
        const Tensor last   = xf[r].slice(1, end - 1, 1);
        const Tensor target = carried.slice(1, carried_last_column(end, carried.ne[1]), 1);
        CUDA_CHECK(
            ::ninfer::memcpy_device_async(target.data, last.data, last.bytes(), rank_stream(rank)));
    }
    prefill_split_frontier_    = -1;
    prefill_rewrite_frontiers_ = {};
    timing.begin_wait();
    window.observe();
    ctx_.synchronize();
    if (ranks == 2) { tp_->execution->dev[1]->synchronize(); }
    timing.end_wait();
    window.end();
    reset_arenas();
    return PrefillChunkResult{.processed_tokens  = static_cast<std::uint32_t>(end_i - base_i),
                              .last_chunk_tokens = static_cast<std::uint32_t>(end),
                              .finalized         = is_last,
                              .timing            = timing.finish()};
}

// ---- Decode and verification
// ---------------------------------------------------------------------

void TextContext::ordinary_decode_batch(const Tensor& ids, const Tensor& cache_positions,
                                        const Tensor& kv_table_rows,
                                        const Tensor& linear_state_source_slots,
                                        const Tensor& linear_state_destination_slots,
                                        ops::CausalAttentionExecutionEnvelope envelope,
                                        Tensor& hidden, Tensor& logits,
                                        const SampleRequest* sample) {
    const int ranks          = width();
    const std::int32_t batch = ids.ne[0];
    const std::int32_t H     = dimension(config_.hidden_size);
    require_shape(hidden, DType::BF16, {H, batch}, "decode hidden");
    RankTensors rank_ids_{ids, Tensor{}}, cache{cache_positions, Tensor{}},
        rows{kv_table_rows, Tensor{}}, sources{linear_state_source_slots, Tensor{}},
        destinations{linear_state_destination_slots, Tensor{}};
    if (ranks == 2) {
        if (tp_->ordinary == nullptr) {
            throw std::logic_error("tensor-parallel decode requires rank 1's ordinary frame");
        }
        const OrdinaryPeerFrame& frame = *tp_->ordinary;
        rank_ids_[1]                   = frame.tokens.slice(0, 0, batch);
        cache[1]                       = frame.cache_positions.slice(0, 0, batch);
        rows[1]                        = frame.text_kv_table_rows.slice(0, 0, batch);
        sources[1]                     = frame.state_source_slots.slice(0, 0, batch);
        destinations[1]                = frame.state_destination_slots.slice(0, 0, batch);
    }
    std::optional<ScopedCurrentDevice> device;
    if (ranks == 2) { device.emplace(ctx_.device); }
    reset_arenas();
    {
        std::array<ForwardRank<WorkspaceArena>, 2> rank_ops;
        for (int rank = 0; rank < ranks; ++rank) {
            const auto r = static_cast<std::size_t>(rank);
            ForwardColumns columns;
            columns.width             = 1;
            columns.batch             = batch;
            columns.cache_positions   = &cache[r];
            columns.table_rows        = &rows[r];
            columns.max_visible       = envelope.max_visible_keys;
            columns.prefill           = false;
            columns.source_slots      = &sources[r];
            columns.destination_slots = &destinations[r];
            rank_ops[r]               = forward_rank(rank, columns,
                                                     {.kv     = &rank_decoder(rank, "decode"),
                                                      .linear = &rank_state(rank),
                                                      .taps   = nullptr});
        }
        RankTensors x{hidden, Tensor{}};
        if (ranks == 2) { x[1] = tp_->work->alloc(DType::BF16, {H, batch}); }
        Forward<WorkspaceArena> forward(config_, rank_ops, ranks, collectives(), batch, batch);
        forward.run(rank_ids_, x);
        const Tensor f32 = round_logits(x, logits);
        if (sample != nullptr) { sample_logits(logits, f32, *sample); }
    }
    reset_arenas();
}

void TextContext::target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                                      const Tensor& valid_columns, const Tensor& kv_table_rows,
                                      const Tensor& linear_state_source_slots,
                                      ops::CausalAttentionExecutionEnvelope envelope,
                                      Tensor& hidden, Tensor& logits, Tensor& target_tokens) {
    target_verify_batch(RankTensors{ids, Tensor{}}, RankTensors{cache_positions, Tensor{}},
                        RankTensors{valid_columns, Tensor{}}, RankTensors{kv_table_rows, Tensor{}},
                        RankTensors{linear_state_source_slots, Tensor{}}, envelope,
                        RankTensors{hidden, Tensor{}}, logits, target_tokens);
}

void TextContext::target_verify_batch(const RankTensors& ids, const RankTensors& cache_positions,
                                      const RankTensors& valid_columns,
                                      const RankTensors& kv_table_rows,
                                      const RankTensors& linear_state_source_slots,
                                      ops::CausalAttentionExecutionEnvelope envelope,
                                      const RankTensors& hidden, Tensor& logits,
                                      Tensor& target_tokens) {
    const int ranks      = width();
    const std::int32_t W = ids[0].ne[0];
    const std::int32_t B = ids[0].ne[1];
    const std::int32_t T = W * B;
    const std::int32_t H = dimension(config_.hidden_size);
    if (W < 2 || B <= 0) {
        throw std::invalid_argument("Mistral 5 verification window needs at least two columns");
    }
    if (gdn_state_action_ != GdnStateAction::RecordForReplay || replay_records_ == nullptr) {
        throw std::logic_error("Mistral 5 verification requires ReplaySSM records");
    }
    for (int rank = 0; rank < ranks; ++rank) {
        const auto r = static_cast<std::size_t>(rank);
        require_shape(ids[r], DType::I32, {W, B}, "verify ids");
        require_shape(hidden[r], DType::BF16, {H, W, B}, "verify hidden");
    }
    require_shape(target_tokens, DType::I32, {W, B}, "verify tokens");
    std::optional<ScopedCurrentDevice> device;
    if (ranks == 2) { device.emplace(ctx_.device); }
    reset_arenas();
    {
        std::array<ForwardRank<WorkspaceArena>, 2> rank_ops;
        RankTensors flat_ids, x;
        for (int rank = 0; rank < ranks; ++rank) {
            const auto r = static_cast<std::size_t>(rank);
            ForwardColumns columns;
            columns.width             = W;
            columns.batch             = B;
            columns.cache_positions   = &cache_positions[r];
            columns.valid_columns     = &valid_columns[r];
            columns.table_rows        = &kv_table_rows[r];
            columns.max_visible       = envelope.max_visible_keys;
            columns.prefill           = false;
            columns.source_slots      = &linear_state_source_slots[r];
            columns.destination_slots = &linear_state_source_slots[r];
            columns.replay_records    = &rank_replay_records(rank);
            rank_ops[r]               = forward_rank(rank, columns,
                                                     {.kv     = &rank_decoder(rank, "verification"),
                                                      .linear = &rank_state(rank),
                                                      .taps   = nullptr});
            flat_ids[r]               = ids[r].view({T});
            x[r]                      = hidden[r].view({H, T});
        }
        Forward<WorkspaceArena> forward(config_, rank_ops, ranks, collectives(), T, T);
        forward.run(flat_ids, x);
        Tensor flat_logits = logits.view({dimension(config_.vocab_size), T});
        Tensor flat_tokens = target_tokens.view({T});
        const Tensor f32   = round_logits(x, flat_logits);
        ops::greedy_argmax_f32(f32, nullptr, dimension(config_.vocab_size), flat_tokens,
                               ctx_.stream);
    }
    reset_arenas();
}

// ---- MTP --------------------------------------------------------------------------------------

void TextContext::mtp_columns(const RankTensors& ids, const RankTensors& hidden, RankTensors& out,
                              const ForwardColumns& columns,
                              std::array<const Tensor*, 2> rank_columns, bool append_only,
                              std::array<const Tensor*, 2> image_rows,
                              std::array<const Tensor*, 2> image_columns) {
    const int ranks = width();
    std::array<MtpForward<WorkspaceArena>::Rank, 2> rank_ops;
    for (int rank = 0; rank < ranks; ++rank) {
        const auto r = static_cast<std::size_t>(rank);
        (void)rank_mtp(rank, "MTP layer");
        auto& o      = rank_ops[r];
        o.config     = tp2() ? &*shard_config_ : &config_;
        o.parameters = &rank_parameters(rank);
        o.work       = &rank_work(rank);
        o.stream     = rank_stream(rank);
        o.device     = tp2() ? rank_device(rank) : 0;
        o.columns    = columns;
        // rank_columns: {cache_positions, valid_columns, table_rows} triples flattened per rank.
        o.columns.cache_positions = rank_columns[r] + 0;
        o.columns.valid_columns =
            rank_columns[r][1].data != nullptr ? rank_columns[r] + 1 : nullptr;
        o.columns.table_rows    = rank_columns[r] + 2;
        o.columns.image_rows    = image_rows[r];
        o.columns.image_columns = image_columns[r];
        o.kv                    = rank_decoder(rank, "MTP layer").mtp_cache();
        if (const RankExperts* experts = rank == 0 ? experts_ : tp_->experts) {
            o.experts      = experts->backend;
            o.expert_banks = experts->banks;
        }
    }
    const std::int32_t T = columns.width * columns.batch;
    MtpForward<WorkspaceArena> forward(config_, rank_ops, ranks, collectives(), T, T);
    forward.run(ids, hidden, out, append_only);
}

void TextContext::mtp_forward_decode_batch(const Tensor& ids, const Tensor& hidden,
                                           const Tensor& cache_positions,
                                           const Tensor& valid_columns, const Tensor& kv_table_rows,
                                           ops::CausalAttentionExecutionEnvelope envelope,
                                           Tensor& mtp_hidden) {
    mtp_forward_decode_batch(
        RankTensors{ids, Tensor{}}, RankTensors{hidden, Tensor{}},
        RankTensors{cache_positions, Tensor{}}, RankTensors{valid_columns, Tensor{}},
        RankTensors{kv_table_rows, Tensor{}}, envelope, RankTensors{mtp_hidden, Tensor{}});
}

void TextContext::mtp_forward_decode_batch(const RankTensors& ids, const RankTensors& hidden,
                                           const RankTensors& cache_positions,
                                           const RankTensors& valid_columns,
                                           const RankTensors& kv_table_rows,
                                           ops::CausalAttentionExecutionEnvelope envelope,
                                           const RankTensors& mtp_hidden) {
    const int ranks      = width();
    const std::int32_t W = ids[0].ne[0];
    const std::int32_t B = ids[0].ne[1];
    const std::int32_t T = W * B;
    const std::int32_t H = dimension(config_.hidden_size);
    std::optional<ScopedCurrentDevice> device;
    if (ranks == 2) { device.emplace(ctx_.device); }
    const RankScopes scope({&work_, tp2() ? tp_->work : nullptr});
    nvtx::ScopedRange range(nvtx::Name::MtpForward, nvtx::Category::Mtp,
                            static_cast<std::uint64_t>(T));
    const RankTensors ids_by_rank = ids[1].data != nullptr ? ids : rank_ids(ids[0]);
    RankTensors flat_ids, in, out;
    std::array<std::array<Tensor, 3>, 2> operands;
    for (int rank = 0; rank < ranks; ++rank) {
        const auto r = static_cast<std::size_t>(rank);
        flat_ids[r]  = ids_by_rank[r].view({T});
        in[r]        = hidden[r].view({H, T});
        out[r]       = mtp_hidden[r].view({H, T});
        operands[r]  = {cache_positions[r], valid_columns[r], kv_table_rows[r]};
    }
    ForwardColumns columns;
    columns.width       = W;
    columns.batch       = B;
    columns.max_visible = envelope.max_visible_keys;
    columns.prefill     = false;
    mtp_columns(flat_ids, in, out, columns, {operands[0].data(), operands[1].data()}, false);
}

void TextContext::mtp_propose_batch(const Tensor& hidden, Tensor& logits, Tensor& draft_tokens,
                                    Tensor* draft_logprobs) {
    mtp_propose_batch(RankTensors{hidden, Tensor{}}, logits, draft_tokens, draft_logprobs);
}

void TextContext::mtp_propose_batch(const RankTensors& hidden, Tensor& logits, Tensor& draft_tokens,
                                    Tensor* draft_logprobs) {
    const std::int32_t B = hidden[0].ne[1];
    const std::int32_t H = dimension(config_.hidden_size);
    for (int rank = 0; rank < width(); ++rank) {
        require_shape(hidden[static_cast<std::size_t>(rank)], DType::BF16, {H, B},
                      "MTP proposal hidden");
    }
    std::optional<ScopedCurrentDevice> device;
    if (tp2()) { device.emplace(ctx_.device); }
    nvtx::ScopedRange range(nvtx::Name::MtpProposal, nvtx::Category::Mtp,
                            static_cast<std::uint64_t>(B));
    propose(hidden, logits, draft_tokens, draft_logprobs);
}

void TextContext::mtp_forward_batch(const Tensor& ids, const Tensor& hidden,
                                    const Tensor& positions,
                                    ops::CausalAttentionExecutionEnvelope envelope,
                                    Tensor& mtp_hidden, int logits_column, Tensor* logits,
                                    Tensor* draft_token) {
    mtp_forward_batch(ids, RankTensors{hidden, Tensor{}}, RankTensors{positions, Tensor{}},
                      envelope, RankTensors{mtp_hidden, Tensor{}}, logits_column, logits,
                      draft_token);
}

void TextContext::mtp_forward_batch(const Tensor& ids, const RankTensors& hidden,
                                    const RankTensors& positions,
                                    ops::CausalAttentionExecutionEnvelope envelope,
                                    const RankTensors& mtp_hidden, int logits_column,
                                    Tensor* logits, Tensor* draft_token) {
    const int ranks      = width();
    const std::int32_t T = ids.ne[0];
    const std::int32_t H = dimension(config_.hidden_size);
    if (logits_column >= T ||
        (logits_column >= 0) != (logits != nullptr && draft_token != nullptr)) {
        throw std::invalid_argument("Mistral 5 MTP batch proposal column is outside the batch");
    }
    std::optional<ScopedCurrentDevice> device;
    if (ranks == 2) { device.emplace(ctx_.device); }
    const RankScopes scope({&work_, tp2() ? tp_->work : nullptr});
    const RankTensors ids_by_rank = rank_ids(ids);
    std::array<std::array<Tensor, 3>, 2> operands;
    RankTensors in, out;
    for (int rank = 0; rank < ranks; ++rank) {
        const auto r = static_cast<std::size_t>(rank);
        operands[r]  = {positions[r], Tensor{},
                       rank == 0 ? io_.backend_kv_table_row : tp_->backend_kv_table_row};
        in[r]        = hidden[r].view({H, T});
        out[r]       = mtp_hidden[r].view({H, T});
    }
    ForwardColumns columns;
    columns.width       = T;
    columns.batch       = 1;
    columns.max_visible = envelope.max_visible_keys;
    columns.prefill     = true;
    RankTensors outputs = out;
    mtp_columns(ids_by_rank, in, outputs, columns, {operands[0].data(), operands[1].data()}, false);
    if (logits_column < 0) { return; }
    RankTensors column;
    for (int rank = 0; rank < ranks; ++rank) {
        const auto r = static_cast<std::size_t>(rank);
        column[r]    = out[r].slice(1, logits_column, 1);
    }
    propose(column, *logits, *draft_token, nullptr);
}

void TextContext::mtp_forward_ar_step(const Tensor& token, const Tensor& previous_hidden,
                                      const Tensor& position,
                                      ops::CausalAttentionExecutionEnvelope envelope,
                                      Tensor& mtp_hidden, Tensor& logits, Tensor& draft_token) {
    mtp_forward_ar_step(token, RankTensors{previous_hidden, Tensor{}},
                        RankTensors{position, Tensor{}}, envelope,
                        RankTensors{mtp_hidden, Tensor{}}, logits, draft_token);
}

void TextContext::mtp_forward_ar_step(const Tensor& token, const RankTensors& previous_hidden,
                                      const RankTensors& position,
                                      ops::CausalAttentionExecutionEnvelope envelope,
                                      const RankTensors& mtp_hidden, Tensor& logits,
                                      Tensor& draft_token) {
    mtp_forward_batch(token, previous_hidden, position, envelope, mtp_hidden, 0, &logits,
                      &draft_token);
}

// The MTP prompt alignment of one prefill chunk: column i pairs the target's x_final at prompt
// position p with the token at p + 1 (the generated first token past the prompt's end) and
// appends the MTP K/V at p. Columns that propose nothing run append-only; the last prompt column
// of the last chunk runs the layer and drafts mtp_proposal_extent tokens.
void TextContext::mtp_prompt_chunk(std::span<const int> prompt, std::uint32_t base, int len,
                                   bool is_last, const RankTensors& xf,
                                   const RankTensors& positions, const vision::Chunk* image) {
    const int ranks             = width();
    cudaStream_t s              = ctx_.stream;
    const auto alignment_tokens = static_cast<std::uint32_t>(prompt.size());
    const MtpAlignmentWindow window =
        plan_mtp_alignment_window(alignment_tokens, base, static_cast<std::uint32_t>(len));
    const int prompt_columns = len - static_cast<int>(window.final_column_uses_generated_token);
    const RankScopes scope({&work_, tp2() ? tp_->work : nullptr});
    nvtx::ScopedRange range(nvtx::Name::PrefillMtpChunk, nvtx::Category::Mtp,
                            static_cast<std::uint64_t>(len));
    Tensor mtp_ids = work_.alloc(DType::I32, {len});
    if (prompt_columns != 0) {
        CUDA_CHECK(cudaMemcpyAsync(mtp_ids.data, prompt.data() + window.shifted_embedding_begin,
                                   static_cast<std::size_t>(prompt_columns) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, s));
    }
    if (window.final_column_uses_generated_token) {
        CUDA_CHECK(::ninfer::memcpy_device_async(mtp_ids.slice(0, len - 1, 1).data, io_.token.data,
                                                 sizeof(std::int32_t), s));
    }
    const RankTensors ids     = rank_ids(mtp_ids);
    const bool propose        = is_last && mtp_proposal_extent_ != 0;
    const std::int32_t T      = len;
    const std::int32_t append = propose ? T - 1 : T;
    const std::int32_t H      = dimension(config_.hidden_size);
    const auto max_visible    = static_cast<std::uint32_t>(static_cast<int>(base) + len);
    const auto cols = [&](const RankTensors& t, int axis, std::int32_t first, std::int32_t n) {
        RankTensors out;
        for (int rank = 0; rank < ranks; ++rank) {
            out[static_cast<std::size_t>(rank)] =
                t[static_cast<std::size_t>(rank)].slice(axis, first, n);
        }
        return out;
    };
    // Columns [first, first + n) read positions (base + first, base + first + n]: the item's rows
    // there (sorted, so one run of its merged embeddings) go to columns q - base - first - 1.
    const auto image_columns = [&](std::int32_t first, std::int32_t n, RankTensors& rows,
                                   RankTensors& columns) {
        if (image == nullptr || !image->item) { return false; }
        const std::span<const std::int32_t> scatter = image->token_positions;
        const std::int32_t lo                       = static_cast<std::int32_t>(base) + first + 1;
        const auto begin_it = std::lower_bound(scatter.begin(), scatter.end(), lo);
        const auto end_it   = std::lower_bound(begin_it, scatter.end(), lo + n);
        if (begin_it == end_it) { return false; }
        std::vector<std::int32_t> host;
        host.reserve(static_cast<std::size_t>(end_it - begin_it));
        for (auto it = begin_it; it != end_it; ++it) { host.push_back(*it - lo); }
        const auto merged_begin = static_cast<std::int32_t>(begin_it - scatter.begin());
        const auto count        = static_cast<std::int32_t>(host.size());
        for (int rank = 0; rank < ranks; ++rank) {
            const auto r = static_cast<std::size_t>(rank);
            std::optional<ScopedCurrentDevice> current;
            if (ranks == 2) { current.emplace(rank_device(rank)); }
            columns[r] = rank_work(rank).alloc(DType::I32, {count});
            CUDA_CHECK(cudaMemcpyAsync(columns[r].data, host.data(), columns[r].bytes(),
                                       cudaMemcpyHostToDevice, rank_stream(rank)));
            const Tensor& merged = rank == 0 ? image->embeddings : image->peer_embeddings;
            rows[r]              = merged.slice(1, merged_begin, count);
        }
        return true;
    };
    const auto run = [&](std::int32_t first, std::int32_t n, RankTensors& out, bool append_only) {
        RankTensors image_rows, image_cols;
        const bool has_image = image_columns(first, n, image_rows, image_cols);
        std::array<const Tensor*, 2> rows_by_rank{}, cols_by_rank{};
        if (has_image) {
            for (int rank = 0; rank < ranks; ++rank) {
                const auto r    = static_cast<std::size_t>(rank);
                rows_by_rank[r] = &image_rows[r];
                cols_by_rank[r] = &image_cols[r];
            }
        }
        std::array<std::array<Tensor, 3>, 2> operands;
        const RankTensors pos = cols(positions, 0, first, n);
        for (int rank = 0; rank < ranks; ++rank) {
            const auto r = static_cast<std::size_t>(rank);
            operands[r]  = {pos[r], Tensor{},
                           rank == 0 ? io_.backend_kv_table_row : tp_->backend_kv_table_row};
        }
        ForwardColumns columns;
        columns.width       = n;
        columns.batch       = 1;
        columns.max_visible = max_visible;
        columns.prefill     = true;
        mtp_columns(cols(ids, 0, first, n), cols(xf, 1, first, n), out, columns,
                    {operands[0].data(), operands[1].data()}, append_only, rows_by_rank,
                    cols_by_rank);
    };
    if (append > 0) {
        RankTensors none;
        run(0, append, none, true);
    }
    if (!propose) { return; }
    RankTensors ar_hidden{io_.mtp->ar_hidden, ranks == 2 ? tp_->mtp->ar_hidden : Tensor{}};
    run(T - 1, 1, ar_hidden, false);
    (void)H;
    mtp_drafts(ar_hidden, max_visible);
}

void TextContext::mtp_drafts(RankTensors& ar_hidden, std::uint32_t max_visible) {
    const int ranks = width();
    Tensor logits   = io_.logits.slice(1, 0, 1);
    Tensor draft0   = io_.mtp->draft_tokens.slice(0, 0, 1);
    propose(ar_hidden, logits, draft0, nullptr);
    const RankTensors ar_position{io_.mtp->position.slice(0, 0, 1),
                                  ranks == 2 ? tp_->mtp->position.slice(0, 0, 1) : Tensor{}};
    for (int rank = 0; rank < ranks; ++rank) {
        std::optional<ScopedCurrentDevice> current;
        if (ranks == 2) { current.emplace(rank_device(rank)); }
        Tensor p = ar_position[static_cast<std::size_t>(rank)];
        ops::set_i32_scalar(p, static_cast<std::int32_t>(max_visible), rank_stream(rank));
    }
    const std::int32_t H = dimension(config_.hidden_size);
    for (int i = 1; i < static_cast<int>(mtp_proposal_extent_); ++i) {
        const RankScopes step_scope({&work_, tp2() ? tp_->work : nullptr});
        const Tensor previous = io_.mtp->draft_tokens.slice(0, i - 1, 1);
        Tensor next           = io_.mtp->draft_tokens.slice(0, i, 1);
        RankTensors next_hidden;
        for (int rank = 0; rank < ranks; ++rank) {
            next_hidden[static_cast<std::size_t>(rank)] =
                rank_work(rank).alloc(DType::BF16, {H, 1});
        }
        const auto visible = max_visible + static_cast<std::uint32_t>(i);
        mtp_forward_batch(previous, ar_hidden, ar_position,
                          ops::CausalAttentionExecutionEnvelope{visible, visible}, next_hidden, 0,
                          &logits, &next);
        for (int rank = 0; rank < ranks; ++rank) {
            const auto r = static_cast<std::size_t>(rank);
            std::optional<ScopedCurrentDevice> current;
            if (ranks == 2) { current.emplace(rank_device(rank)); }
            CUDA_CHECK(::ninfer::memcpy_device_async(ar_hidden[r].data, next_hidden[r].data,
                                                     ar_hidden[r].bytes(), rank_stream(rank)));
            Tensor p = ar_position[r];
            ops::increment_i32_scalar(p, rank_stream(rank));
        }
    }
}

} // namespace ninfer::models::mistral5::execution
