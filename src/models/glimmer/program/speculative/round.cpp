#include "models/glimmer/program/speculative/round.h"

#include "core/device.h"
#include "core/device_scope.h"
#include "ninfer/ops/allreduce.h"
#include "ninfer/ops/glimmer_argmax.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/speculative_round.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::models::glimmer::speculative {
namespace {

static_assert(std::is_trivially_copyable_v<VerifyIngress> &&
              std::is_trivially_copyable_v<VerifyEgress>);
static_assert(sizeof(TokenId) == 4);

[[nodiscard]] std::size_t at(int rank) { return static_cast<std::size_t>(rank); }

// An I32 view of `count` words at byte `offset` of `buffer`.
[[nodiscard]] Tensor words(const DeviceBuffer& buffer, std::size_t offset,
                           std::initializer_list<std::int32_t> shape) {
    return Tensor(static_cast<std::byte*>(buffer.p) + offset, DType::I32, shape);
}

// The proposals of `rows` rows of `drafts` from the operands of an ingress record on every rank, at
// most `width` pending columns each, written over the record's drafts.
[[nodiscard]] draft::DFlash2Round proposals_of(const std::array<const DeviceBuffer*, 2>& records,
                                               int ranks, std::int32_t rows, std::int32_t drafts,
                                               std::int32_t width,
                                               const std::array<Tensor, 2>& lanes) {
    draft::DFlash2Round out{.rows = rows, .proposals = drafts, .width = width, .lanes = lanes};
    for (int r = 0; r < ranks; ++r) {
        const DeviceBuffer& record = *records[at(r)];
        out.anchor[at(r)]          = words(record, offsetof(VerifyIngress, anchor), {rows});
        out.frontier[at(r)]        = words(record, offsetof(VerifyIngress, frontier), {rows});
        out.pending[at(r)]         = words(record, offsetof(VerifyIngress, pending), {rows});
        out.drafts[at(r)] = words(record, offsetof(VerifyIngress, drafts), {rows * drafts});
        out.draw[at(r)]   = reinterpret_cast<const ops::SamplingConfig*>(
            static_cast<const std::byte*>(record.p) + offsetof(VerifyIngress, proposal));
    }
    return out;
}

} // namespace

void RankGraph::synchronize() const {
    for (int r = 0; r < width_; ++r) {
        const ScopedCurrentDevice scope(ranks_[at(r)].device);
        CUDA_CHECK(cudaStreamSynchronize(ranks_[at(r)].stream));
    }
}

std::size_t RankGraph::nodes() const { return definition_.ready() ? definition_.node_count() : 0; }

void RankGraph::run(const std::function<void()>& body, bool graph) {
    synchronize();
    if (!graph) {
        body();
        synchronize();
        return;
    }
    const ScopedCurrentDevice scope(ranks_[0].device);
    const cudaStream_t stream = ranks_[0].stream, peer = ranks_[1].stream;
    if (!graph_.ready()) {
        if (width_ == 2) {
            definition_.capture(stream, body, DecodeGraphPeerCapture{bridge_, peer});
        } else {
            definition_.capture(stream, body);
        }
        graph_.instantiate(definition_);
        graph_.upload(stream);
        synchronize();
    }
    if (width_ == 2) { bridge_->gate_launch(peer, stream); }
    graph_.launch(stream);
    if (width_ == 2) { bridge_->gate_peer_after_launch(peer, stream); }
    synchronize();
}

DraftRound::DraftRound(std::array<RoundRank, 2> ranks, int width,
                       const DecodeGraphPeerBridge* bridge, std::uint32_t drafts,
                       std::uint32_t pending, draft::DFlash2Drafter& drafter)
    : ranks_(ranks), width_(width), drafts_(drafts), pending_(pending), drafter_(drafter),
      graph_(ranks, width, bridge) {
    if (drafts == 0 || drafts > std::min(kMaxDrafts, drafter.proposals()) || pending == 0 ||
        pending > kMaxWidth || (width != 1 && width != 2) || (width == 2 && bridge == nullptr)) {
        throw std::invalid_argument(
            "Glimmer draft round: invalid drafts, pending columns or ranks");
    }
    for (int r = 0; r < width_; ++r) {
        const ScopedCurrentDevice scope(ranks_[at(r)].device);
        record_[at(r)] = std::make_unique<DeviceBuffer>(sizeof(VerifyIngress));
    }
    const ScopedCurrentDevice scope(ranks_[0].device);
    egress_   = std::make_unique<DeviceBuffer>(sizeof(DraftEgress));
    host_     = std::make_unique<PinnedHostBuffer>(sizeof(VerifyIngress) + sizeof(DraftEgress));
    ingress() = VerifyIngress{};
}

DraftRound::~DraftRound() = default;

VerifyIngress& DraftRound::ingress() noexcept {
    return *static_cast<VerifyIngress*>(host_->data());
}

const DraftEgress& DraftRound::egress() const noexcept {
    return *reinterpret_cast<const DraftEgress*>(static_cast<const std::byte*>(host_->data()) +
                                                 sizeof(VerifyIngress));
}

void DraftRound::body() {
    const auto K = static_cast<std::int32_t>(drafts_);
    std::array<Tensor, 2> lanes;
    for (int r = 0; r < width_; ++r) {
        const ScopedCurrentDevice scope(ranks_[at(r)].device);
        CUDA_CHECK(cudaMemcpyAsync(record_[at(r)]->p, host_->data(), sizeof(VerifyIngress),
                                   cudaMemcpyHostToDevice, ranks_[at(r)].stream));
        const KvState& state = *ranks_[at(r)].state;
        lanes[at(r)]         = state.lanes() > 1 ? state.rows(1) : Tensor{};
    }
    draft::DFlash2Round proposals = proposals_of({record_[0].get(), record_[1].get()}, width_, 1, K,
                                                 static_cast<std::int32_t>(pending_), lanes);
    proposals.confidence =
        Tensor(static_cast<std::byte*>(egress_->p) + offsetof(DraftEgress, confidence), DType::FP32,
               {2, K});
    drafter_.propose(proposals);
    const ScopedCurrentDevice scope(ranks_[0].device);
    const cudaStream_t stream = ranks_[0].stream;
    CUDA_CHECK(::ninfer::memcpy_device_async(
        static_cast<std::byte*>(egress_->p) + offsetof(DraftEgress, drafts),
        proposals.drafts[0].data, std::size_t(K) * sizeof(TokenId), stream));
    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(host_->data()) + sizeof(VerifyIngress),
                               egress_->p, sizeof(DraftEgress), cudaMemcpyDeviceToHost, stream));
}

void DraftRound::launch(bool graph) {
    const VerifyIngress& in = ingress();
    if (in.frontier[0] < 0 || in.pending[0] < 0 || in.pending[0] > in.frontier[0] ||
        in.pending[0] > static_cast<std::int32_t>(pending_)) {
        throw std::invalid_argument(
            "Glimmer draft round: the frontier or the pending columns are out of range");
    }
    graph_.run([this] { body(); }, graph);
}

// Rank r's device side of the round. Rank 0 also holds the egress record, the column argmax and
// the sampling configurations of the acceptance.
struct VerifyRound::Rank {
    static constexpr std::size_t kPairBytes = std::size_t(kMaxWidth) * 4 * sizeof(float);

    DeviceBuffer ingress{sizeof(VerifyIngress)};
    DeviceBuffer physical{kMaxRows * 4}; // I32 [B] = K: the extents of the verify inputs
    DeviceBuffer columns{kMaxRows * 4};  // I32 [B] = K + 1: the columns whose features are kept
    DeviceBuffer ids{kMaxWidth * 4};
    DeviceBuffer positions{kMaxWidth * 4};
    DeviceBuffer egress{sizeof(VerifyEgress)};
    DeviceBuffer targets{kMaxWidth * 4};
    DeviceBuffer sampling{kMaxRows * sizeof(ops::SamplingConfig)};
    DeviceBuffer partials{ops::glimmer_argmax_partial_bytes(kMaxWidth)};
    DeviceBuffer pairs{kPairBytes}; // both ranks' best rows (glimmer_argmax_pack)
    DeviceBuffer staging{kPairBytes};
    Tensor positions_view;
};

VerifyRound::VerifyRound(const TextConfig& config, std::array<RoundRank, 2> ranks, int width,
                         execution::ForwardCollectives collectives,
                         const DecodeGraphPeerBridge* bridge, std::uint32_t rows,
                         std::uint32_t drafts, execution::ForwardBounds bounds,
                         std::array<void*, 2> logits, draft::DFlash2Drafter* drafter, Drafts source)
    : config_(config), ranks_(ranks), width_(width), collectives_(collectives), rows_(rows),
      drafts_(drafts), bounds_(bounds), drafter_(drafter), source_(source),
      graph_(ranks, width, bridge) {
    if (drafts == 0 || drafts > kMaxDrafts || rows == 0 || rows > kMaxRows ||
        rows * (drafts + 1U) > kMaxWidth || (drafter != nullptr && drafts > drafter->proposals())) {
        throw std::invalid_argument("Glimmer verification round: rows of 1.." +
                                    std::to_string(kMaxDrafts) +
                                    " drafts, at most the drafter's, and at most " +
                                    std::to_string(kMaxWidth) + " columns in all");
    }
    const auto columns = static_cast<std::int32_t>(rows * (drafts + 1U));
    if ((width != 1 && width != 2) || (width == 2 && bridge == nullptr) || logits[0] == nullptr ||
        (width == 2 && logits[1] == nullptr) || bounds.max_tokens < columns ||
        bounds.max_logit_columns < columns) {
        throw std::invalid_argument("Glimmer verification round: invalid width or bounds");
    }
    for (int r = 0; r < width_; ++r) {
        const RoundRank& rank = ranks_[at(r)];
        if (rank.config == nullptr || rank.parameters == nullptr || rank.work == nullptr ||
            rank.state == nullptr || rank.state->lanes() < rows) {
            throw std::invalid_argument("Glimmer verification round: incomplete rank " +
                                        std::to_string(r));
        }
        const ScopedCurrentDevice scope(rank.device);
        rank_[at(r)] = std::make_unique<Rank>();
        Rank& own    = *rank_[at(r)];
        std::array<std::int32_t, kMaxRows> words{};
        words.fill(static_cast<std::int32_t>(drafts));
        own.physical.copy_from_host(words.data(), sizeof(words));
        words.fill(static_cast<std::int32_t>(drafts + 1U));
        own.columns.copy_from_host(words.data(), sizeof(words));
        own.positions_view = Tensor(own.positions.p, DType::I32, {columns});
        logits_[at(r)] =
            Tensor(logits[at(r)], DType::FP32, {rank.parameters->text.head_rows, columns});
        if (r == 0) {
            const std::array<ops::SamplingConfig, kMaxRows> greedy{};
            own.sampling.copy_from_host(greedy.data(), sizeof(greedy));
        }
    }
    const ScopedCurrentDevice scope(ranks_[0].device);
    const auto V = static_cast<std::int32_t>(config_.vocab_size);
    const auto K = static_cast<std::int32_t>(drafts);
    const auto B = static_cast<std::int32_t>(rows);
    accept_work_ = std::make_unique<WorkspaceArena>(std::max<std::size_t>(
        256, ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(V, K, K, B, B)));
    host_        = std::make_unique<PinnedHostBuffer>(sizeof(VerifyIngress) + sizeof(VerifyEgress));
    ingress()    = VerifyIngress{};
}

VerifyRound::~VerifyRound() = default;

VerifyIngress& VerifyRound::ingress() noexcept {
    return *static_cast<VerifyIngress*>(host_->data());
}

const VerifyEgress& VerifyRound::egress() const noexcept {
    return *reinterpret_cast<const VerifyEgress*>(static_cast<const std::byte*>(host_->data()) +
                                                  sizeof(VerifyIngress));
}

void VerifyRound::body() {
    const auto B                    = static_cast<std::int32_t>(rows_);
    const auto K                    = static_cast<std::int32_t>(drafts_);
    const auto T                    = K + 1;
    const auto V                    = static_cast<std::int32_t>(config_.vocab_size);
    constexpr std::size_t kAnchor   = offsetof(VerifyIngress, anchor);
    constexpr std::size_t kFrontier = offsetof(VerifyIngress, frontier);
    constexpr std::size_t kExtent   = offsetof(VerifyIngress, extent);
    constexpr std::size_t kDrafts   = offsetof(VerifyIngress, drafts);
    constexpr std::size_t kLicensed = offsetof(VerifyEgress, licensed);
    constexpr std::size_t kCount    = offsetof(VerifyEgress, count);
    constexpr std::size_t kAccepted = offsetof(VerifyEgress, accepted);

    // 1-2. Every rank uploads the record; a proposing drafter writes over the record's drafts.
    std::array<Tensor, 2> lanes;
    for (int r = 0; r < width_; ++r) {
        const ScopedCurrentDevice scope(ranks_[at(r)].device);
        CUDA_CHECK(cudaMemcpyAsync(rank_[at(r)]->ingress.p, host_->data(), sizeof(VerifyIngress),
                                   cudaMemcpyHostToDevice, stream(r)));
        const KvState& state = *ranks_[at(r)].state;
        lanes[at(r)]         = state.lanes() > 1 ? state.rows(B) : Tensor{};
    }
    if (drafter_ != nullptr && source_ == Drafts::Proposed) {
        std::array<const DeviceBuffer*, 2> records{};
        for (int r = 0; r < width_; ++r) { records[at(r)] = &rank_[at(r)]->ingress; }
        drafter_->propose(proposals_of(records, width_, B, K, T, lanes));
    }

    // 3. Every rank derives its own verify inputs.
    std::array<Tensor, 2> ids, kept;
    std::array<execution::ForwardRank<WorkspaceArena>, 2> forward_ranks{};
    for (int r = 0; r < width_; ++r) {
        const RoundRank& rank = ranks_[at(r)];
        Rank& own             = *rank_[at(r)];
        const ScopedCurrentDevice scope(rank.device);
        Tensor verify_ids = words(own.ids, 0, {T, B});
        Tensor positions  = words(own.positions, 0, {T, B});
        ops::speculative_prepare_verify_inputs(
            words(own.ingress, kAnchor, {B}), words(own.ingress, kDrafts, {K, B}),
            words(own.ingress, kFrontier, {B}), words(own.physical, 0, {B}), verify_ids, positions,
            stream(r));
        ids[at(r)]           = words(own.ids, 0, {T * B});
        kept[at(r)]          = words(own.columns, 0, {B});
        forward_ranks[at(r)] = {.config     = rank.config,
                                .parameters = rank.parameters,
                                .work       = rank.work,
                                .stream     = rank.stream,
                                .device     = rank.device,
                                .state      = rank.state,
                                .positions  = &own.positions_view,
                                .features   = drafter_ ? drafter_->sink(r, T * B) : nullptr};
    }

    // 4. The forward of B rows of T = K + 1 columns with every column's capped logits. The graph
    // replays at any frontier: the global attention's envelope is every position of the context.
    const ScopedCurrentDevice scope(ranks_[0].device);
    execution::Forward<WorkspaceArena> forward(config_, forward_ranks, width_, collectives_,
                                               bounds_);
    forward.run(ids,
                execution::ForwardColumns{T * B, B == 1 ? ingress().frontier[0] : 0, T * B, B,
                                          std::uint32_t(T), bounds_.max_context},
                execution::ForwardLogits{.rows = &logits_});
    if (drafter_ != nullptr) { drafter_->keep(lanes, kept, B, T); }

    // 5. The argmax per column, then on rank 0 the greedy acceptance over the true extents.
    Rank& zero      = *rank_[0];
    Tensor targets  = words(zero.targets, 0, {T * B});
    Tensor anchor   = words(zero.ingress, kAnchor, {B});
    Tensor frontier = words(zero.ingress, kFrontier, {B});
    Tensor licensed = words(zero.egress, kLicensed, {T, B});
    Tensor count    = words(zero.egress, kCount, {B});
    Tensor accepted = words(zero.egress, kAccepted, {B});
    choose(targets);
    const Tensor unread(logits_[0].data, DType::BF16, {2 * logits_[0].ne[0], T, B});
    ops::speculative_accept_greedy_drafts(
        targets.view({T, B}), unread, words(zero.ingress, kDrafts, {K, B}),
        words(zero.ingress, kExtent, {B}), frontier, anchor, licensed, count, accepted, V,
        static_cast<const ops::SamplingConfig*>(zero.sampling.p), *accept_work_, stream(0));

    // 6. The egress record (with the round's drafts) to the host.
    CUDA_CHECK(::ninfer::memcpy_device_async(
        static_cast<std::byte*>(zero.egress.p) + offsetof(VerifyEgress, drafts),
        static_cast<const std::byte*>(zero.ingress.p) + kDrafts, sizeof(VerifyEgress::drafts),
        stream(0)));
    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(host_->data()) + sizeof(VerifyIngress),
                               zero.egress.p, sizeof(VerifyEgress), cudaMemcpyDeviceToHost,
                               stream(0)));
}

void VerifyRound::choose(Tensor& targets) {
    const std::int32_t columns = logits_[0].ne[1];
    const auto partials        = [&](Rank& own) {
        return Tensor(own.partials.p, DType::U8, {static_cast<std::int32_t>(own.partials.bytes)});
    };
    if (width_ == 1) {
        Tensor scratch = partials(*rank_[0]);
        ops::glimmer_argmax_f32(logits_[0], ranks_[0].parameters->text.valid_rows, scratch, targets,
                                stream(0));
        return;
    }
    std::array<Tensor, 2> pairs, staging;
    for (int r = 0; r < width_; ++r) {
        const ScopedCurrentDevice scope(ranks_[at(r)].device);
        Rank& own        = *rank_[at(r)];
        Tensor scratch   = partials(own);
        pairs[at(r)]     = Tensor(own.pairs.p, DType::FP32, {2, 2, columns});
        staging[at(r)]   = Tensor(own.staging.p, DType::FP32, {2, 2, columns});
        const auto first = r * logits_[0].ne[0];
        ops::glimmer_argmax_pack(logits_[at(r)], ranks_[at(r)].parameters->text.valid_rows, r,
                                 first, scratch, pairs[at(r)], stream(r));
    }
    ops::allreduce_sum_f32(pairs, staging, nullptr, *collectives_.execution, *collectives_.events);
    ops::glimmer_argmax_select(pairs[0], targets, stream(0));
}

void VerifyRound::launch(bool graph) {
    const VerifyIngress& in = ingress();
    for (std::size_t b = 0; b < rows_; ++b) {
        if (in.extent[b] < 0 || in.extent[b] > static_cast<std::int32_t>(drafts_) ||
            in.frontier[b] < 0 || in.pending[b] < 0 || in.pending[b] > in.frontier[b] ||
            in.pending[b] > static_cast<std::int32_t>(drafts_) + 1 ||
            std::uint64_t(in.frontier[b]) + drafts_ + 1U > ranks_[0].state->max_context()) {
            throw std::invalid_argument(
                "Glimmer verification round: a row's extent, frontier or pending columns are out "
                "of range");
        }
    }
    graph_.run([this] { body(); }, graph);
}

} // namespace ninfer::models::glimmer::speculative
