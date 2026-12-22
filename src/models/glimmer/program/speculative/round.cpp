#include "models/glimmer/program/speculative/round.h"

#include "core/device.h"
#include "core/device_scope.h"
#include "ninfer/ops/m5_head.h"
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

} // namespace

// Rank r's device side of the round. Rank 0 also holds the egress record, the column argmax and
// the sampling configurations of the acceptance.
struct VerifyRound::Rank {
    DeviceBuffer ingress{sizeof(VerifyIngress)};
    DeviceBuffer physical{kMaxRows * 4}; // I32 [B] = K: the extents of the verify inputs
    DeviceBuffer columns{kMaxRows * 4};  // I32 [B] = K + 1: the columns whose features are kept
    DeviceBuffer ids{kMaxWidth * 4};
    DeviceBuffer positions{kMaxWidth * 4};
    DeviceBuffer egress{sizeof(VerifyEgress)};
    DeviceBuffer targets{kMaxWidth * 4};
    DeviceBuffer sampling{kMaxRows * sizeof(ops::SamplingConfig)};
    Tensor positions_view;
};

VerifyRound::VerifyRound(const TextConfig& config, std::array<RoundRank, 2> ranks, int width,
                         execution::ForwardCollectives collectives,
                         const DecodeGraphPeerBridge* bridge, std::uint32_t rows,
                         std::uint32_t drafts, execution::ForwardBounds bounds, void* logits,
                         draft::DFlash2Drafter* drafter)
    : config_(config), ranks_(ranks), width_(width), collectives_(collectives), bridge_(bridge),
      rows_(rows), drafts_(drafts), bounds_(bounds), drafter_(drafter) {
    if (drafts == 0 || drafts > kMaxDrafts || rows == 0 || rows > kMaxRows ||
        rows * (drafts + 1U) > kMaxWidth || (drafter != nullptr && drafts > drafter->proposals())) {
        throw std::invalid_argument("Glimmer verification round: rows of 1.." +
                                    std::to_string(kMaxDrafts) +
                                    " drafts, at most the drafter's, and at most " +
                                    std::to_string(kMaxWidth) + " columns in all");
    }
    const auto columns = static_cast<std::int32_t>(rows * (drafts + 1U));
    if ((width != 1 && width != 2) || (width == 2 && bridge == nullptr) || logits == nullptr ||
        bounds.max_tokens < columns || bounds.max_logit_columns < columns) {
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
        if (r == 0) {
            const std::array<ops::SamplingConfig, kMaxRows> greedy{};
            own.sampling.copy_from_host(greedy.data(), sizeof(greedy));
        }
    }
    const ScopedCurrentDevice scope(ranks_[0].device);
    const auto Vp = static_cast<std::int32_t>(config_.padded_vocab_size);
    const auto V  = static_cast<std::int32_t>(config_.vocab_size);
    const auto K  = static_cast<std::int32_t>(drafts);
    const auto B  = static_cast<std::int32_t>(rows);
    logits_       = Tensor(logits, DType::FP32, {Vp, columns});
    accept_work_  = std::make_unique<WorkspaceArena>(std::max<std::size_t>(
        256, ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(V, K, K, B, B)));
    host_     = std::make_unique<PinnedHostBuffer>(sizeof(VerifyIngress) + sizeof(VerifyEgress));
    ingress() = VerifyIngress{};
}

VerifyRound::~VerifyRound() = default;

VerifyIngress& VerifyRound::ingress() noexcept {
    return *static_cast<VerifyIngress*>(host_->data());
}

const VerifyEgress& VerifyRound::egress() const noexcept {
    return *reinterpret_cast<const VerifyEgress*>(static_cast<const std::byte*>(host_->data()) +
                                                  sizeof(VerifyIngress));
}

std::size_t VerifyRound::graph_nodes() const {
    return definition_.ready() ? definition_.node_count() : 0;
}

void VerifyRound::synchronize() const {
    for (int r = 0; r < width_; ++r) {
        const ScopedCurrentDevice scope(ranks_[at(r)].device);
        CUDA_CHECK(cudaStreamSynchronize(stream(r)));
    }
}

void VerifyRound::body() {
    const auto B                    = static_cast<std::int32_t>(rows_);
    const auto K                    = static_cast<std::int32_t>(drafts_);
    const auto T                    = K + 1;
    const auto Vp                   = static_cast<std::int32_t>(config_.padded_vocab_size);
    const auto V                    = static_cast<std::int32_t>(config_.vocab_size);
    constexpr std::size_t kAnchor   = offsetof(VerifyIngress, anchor);
    constexpr std::size_t kFrontier = offsetof(VerifyIngress, frontier);
    constexpr std::size_t kExtent   = offsetof(VerifyIngress, extent);
    constexpr std::size_t kPending  = offsetof(VerifyIngress, pending);
    constexpr std::size_t kDrafts   = offsetof(VerifyIngress, drafts);
    constexpr std::size_t kLicensed = offsetof(VerifyEgress, licensed);
    constexpr std::size_t kCount    = offsetof(VerifyEgress, count);
    constexpr std::size_t kAccepted = offsetof(VerifyEgress, accepted);

    // 1-2. Every rank uploads the record; a drafter writes its proposals over the record's drafts.
    std::array<Tensor, 2> lanes;
    for (int r = 0; r < width_; ++r) {
        const ScopedCurrentDevice scope(ranks_[at(r)].device);
        CUDA_CHECK(cudaMemcpyAsync(rank_[at(r)]->ingress.p, host_->data(), sizeof(VerifyIngress),
                                   cudaMemcpyHostToDevice, stream(r)));
        const KvState& state = *ranks_[at(r)].state;
        lanes[at(r)]         = state.lanes() > 1 ? state.rows(B) : Tensor{};
    }
    if (drafter_ != nullptr) {
        draft::DFlash2Round proposals{.rows = B, .proposals = K, .width = T, .lanes = lanes};
        for (int r = 0; r < width_; ++r) {
            const DeviceBuffer& record = rank_[at(r)]->ingress;
            proposals.anchor[at(r)]    = words(record, kAnchor, {B});
            proposals.frontier[at(r)]  = words(record, kFrontier, {B});
            proposals.pending[at(r)]   = words(record, kPending, {B});
            proposals.drafts[at(r)]    = words(record, kDrafts, {B * K});
            proposals.draw[at(r)]      = reinterpret_cast<const ops::SamplingConfig*>(
                static_cast<const std::byte*>(record.p) + offsetof(VerifyIngress, proposal));
        }
        drafter_->propose(proposals);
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
                execution::ForwardLogits{&logits_});
    if (drafter_ != nullptr) { drafter_->keep(lanes, kept, B, T); }

    // 5. Rank 0: the argmax per column, greedy acceptance over the true extents.
    Rank& zero      = *rank_[0];
    Tensor targets  = words(zero.targets, 0, {T * B});
    Tensor anchor   = words(zero.ingress, kAnchor, {B});
    Tensor frontier = words(zero.ingress, kFrontier, {B});
    Tensor licensed = words(zero.egress, kLicensed, {T, B});
    Tensor count    = words(zero.egress, kCount, {B});
    Tensor accepted = words(zero.egress, kAccepted, {B});
    ops::greedy_argmax_f32(logits_, nullptr, V, targets, stream(0));
    const Tensor unread(logits_.data, DType::BF16, {2 * Vp, T, B});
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

void VerifyRound::capture() {
    synchronize();
    const ScopedCurrentDevice scope(ranks_[0].device);
    if (width_ == 2) {
        definition_.capture(
            stream(0), [this] { body(); }, DecodeGraphPeerCapture{bridge_, stream(1)});
    } else {
        definition_.capture(stream(0), [this] { body(); });
    }
    graph_.instantiate(definition_);
    graph_.upload(stream(0));
    synchronize();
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
    synchronize();
    if (!graph) {
        body();
        synchronize();
        return;
    }
    if (!graph_.ready()) { capture(); }
    const ScopedCurrentDevice scope(ranks_[0].device);
    if (width_ == 2) { bridge_->gate_launch(stream(1), stream(0)); }
    graph_.launch(stream(0));
    if (width_ == 2) { bridge_->gate_peer_after_launch(stream(1), stream(0)); }
    synchronize();
}

} // namespace ninfer::models::glimmer::speculative
