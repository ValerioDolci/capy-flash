#include "models/inkling2/draft/dflash2.h"

#include "core/device.h"
#include "core/settled_copy.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/sampling.h"

#include <stdexcept>

namespace ninfer::models::inkling2::draft {
namespace {

using drafters::at;

constexpr std::int32_t kStates = std::int32_t(kFeatures);

// A round is one block of the width the drafter is trained on; the workspace also holds the four
// states joined by column.
[[nodiscard]] drafters::DFlash2Extents extents_of(const DFlash2Config& config,
                                                  std::int32_t head_rows, std::int32_t max_width,
                                                  bool image) {
    return {.columns         = std::int32_t(config.block_size),
            .context_columns = max_width,
            .images          = image ? 1U : 0U,
            .context_bytes =
                std::size_t(config.hidden_size) * kFeatures * std::size_t(max_width) * 2,
            .head_bytes = std::size_t(head_rows) * config.proposals() * 2};
}

[[nodiscard]] drafters::DFlash2CoreRank core_rank(const DFlash2Rank& rank) {
    return {rank.config, rank.parameters, {rank.stream, rank.device}};
}

[[nodiscard]] Weight token_embedding(const DFlash2Rank& rank) {
    if (rank.target == nullptr) { return {}; }
    const Model& model = rank.target->model;
    return native_weight(
        model.weight(model.weights().text.token_embedding, rank.target->device).view);
}

// The normed Text token embedding.
void embed(const DFlash2Rank& rank, const Weight& embedding, const Tensor& id, float eps,
           WorkspaceArena& work, Tensor& column) {
    Tensor embedded = work.alloc(DType::BF16, {column.ne[0], 1});
    ops::embedding(id, embedding, embedded, rank.stream);
    ops::rmsnorm(embedded, rank.target->text.embedding_norm, eps, false, column, rank.stream);
}

} // namespace

DFlash2Drafter::DFlash2Drafter(const DFlash2Config& config, std::array<DFlash2Rank, 2> ranks,
                               int width, execution::ForwardCollectives collectives,
                               std::int32_t max_width, bool with_image,
                               std::array<Tensor, 2> features)
    : config_(config), ranks_(drafters::with_targets(ranks, width)), max_width_(max_width),
      embedding_{token_embedding(ranks[0]), token_embedding(ranks[1])},
      core_(config, {core_rank(ranks[0]), core_rank(ranks[1])}, width,
            {collectives.execution, collectives.events},
            extents_of(config, ranks[0].target->text.output_head.weight.n, max_width, with_image),
            [&](int r, const Tensor& id, WorkspaceArena& work, Tensor& column) {
                embed(ranks_[at(r)], embedding_[at(r)], id, config.rms_norm_eps, work, column);
            }) {
    if (max_width < std::int32_t(config.block_size)) {
        throw std::invalid_argument("Inkling 2 DFlash2 drafter: unsupported bounds");
    }
    const auto H = static_cast<std::int32_t>(config.hidden_size);
    core_.ranks().each([&](int r) {
        drafters::Ranks& own = core_.ranks();
        const Tensor& shared = features[at(r)];
        if (shared.data != nullptr &&
            (shared.dtype != DType::BF16 || shared.ne[0] != H || shared.ne[1] != max_width ||
             shared.ne[2] != kStates || shared.nb[1] != std::int64_t(H) * 2)) {
            throw std::invalid_argument(
                "Inkling 2 DFlash2 drafter: shared features are not BF16 [H, max_width, 4]");
        }
        pending_[at(r)] =
            shared.data != nullptr ? shared : own.buffer(r, DType::BF16, {H, max_width, kStates});
        count_[at(r)] = own.buffer(r, DType::I32, {1});
        sampling_[at(r)] =
            own.buffer(r, DType::I32, {std::int32_t((sizeof(ops::SamplingConfig) + 3) / 4)});
        const ops::SamplingConfig greedy{};
        copy_to_device(sampling_[at(r)].data, &greedy, sizeof(greedy));
    });
    clear_pending();
}

DFlash2Drafter::~DFlash2Drafter() = default;

std::size_t DFlash2Drafter::planned_bytes(const DFlash2Config& config, const DFlash2Config& rank,
                                          std::int32_t rows, std::int32_t max_width, bool image,
                                          bool own_features) {
    const std::size_t features =
        std::size_t(config.hidden_size) * std::size_t(max_width) * kFeatures * 2;
    return (own_features ? features : 0) + 4 + sizeof(ops::SamplingConfig) + 4 +
           drafters::DFlash2Core::planned_bytes(config, rank,
                                                extents_of(config, rows, max_width, image));
}

void DFlash2Drafter::check_width(std::int32_t width) const {
    if (width <= 0 || width > max_width_) {
        throw std::invalid_argument("Inkling 2 DFlash2 drafter: a call wider than planned");
    }
}

const execution::FeatureSink* DFlash2Drafter::sink(int rank, std::int32_t width) {
    check_width(width);
    sink_[at(rank)] = {config_.feature_visits, pending_[at(rank)].slice(1, 0, width)};
    return &sink_[at(rank)];
}

void DFlash2Drafter::materialize(const std::array<Tensor, 2>& frontier, std::int32_t width) {
    const drafters::Ranks& own = core_.ranks();
    drafters::DFlash2Context context{.width = width, .frontier = frontier, .count = count_};
    drafters::DFlash2Core::Scopes held;
    core_.open(held);
    own.each([&](int r) {
        // Column t of the projection's input: the four states of column t, in order.
        const Tensor& pending   = pending_[at(r)];
        const std::size_t state = std::size_t(pending.ne[0]) * 2;
        Tensor packed           = own.work(r).alloc(DType::BF16, {kStates * pending.ne[0], width});
        for (std::int32_t j = 0; j < kStates; ++j) {
            CUDA_CHECK(
                cudaMemcpy2DAsync(static_cast<std::byte*>(packed.data) + std::size_t(j) * state,
                                  kFeatures * state, pending.slice(2, j, 1).data, state, state,
                                  std::size_t(width), cudaMemcpyDeviceToDevice, own.stream(r)));
        }
        context.features[at(r)] = packed;
    });
    core_.store_context(context);
}

void DFlash2Drafter::append(std::int32_t first, std::int32_t width) {
    check_width(width);
    const std::array<Tensor, 2> frontier = core_.eager_frontier(first + width);
    core_.ranks().write_word(count_, width);
    materialize(frontier, width);
    clear_pending();
}

void DFlash2Drafter::clear_pending() { core_.ranks().write_word(count_, 0); }

void DFlash2Drafter::catch_up(std::int32_t frontier, std::int32_t width) {
    check_width(width);
    materialize(core_.eager_frontier(frontier), width);
    clear_pending();
}

void DFlash2Drafter::follow(const std::array<Tensor, 2>& frontier, std::int32_t width) {
    check_width(width);
    core_.ranks().reset();
    materialize(frontier, width);
}

void DFlash2Drafter::save_image() { core_.copy_image(0, 0, true); }

void DFlash2Drafter::restore_image() {
    core_.copy_image(0, 0, false);
    clear_pending();
}

void DFlash2Drafter::commit(const std::array<Tensor, 2>& count) {
    const drafters::Ranks& own = core_.ranks();
    own.each([&](int r) {
        CUDA_CHECK(
            ::ninfer::memcpy_device_async(count_[at(r)].data, count[at(r)].data, 4, own.stream(r)));
    });
}

void DFlash2Drafter::propose(const std::array<Tensor, 2>& anchor,
                             const std::array<Tensor, 2>& frontier,
                             const std::array<Tensor, 2>& drafts, std::int32_t width,
                             std::int32_t proposals) {
    check_width(width);
    if (proposals < 1 || proposals > std::int32_t(config_.proposals())) {
        throw std::invalid_argument("Inkling 2 DFlash2 drafter: proposals out of range");
    }
    const drafters::Ranks& own = core_.ranks();
    own.reset();
    materialize(frontier, width);

    drafters::DFlash2Blocks block{.width = std::int32_t(config_.block_size), .frontier = frontier};
    core_.begin_blocks(block);
    own.each([&](int r) {
        Tensor column = block.anchor(r, 0);
        embed(ranks_[at(r)], embedding_[at(r)], anchor[at(r)], config_.rms_norm_eps, own.work(r),
              column);
    });
    core_.run_layers(block);

    std::array<Tensor, 2> states;
    std::array<const ops::SamplingConfig*, 2> greedy{};
    const auto first_rows = ranks_[0].target->text.output_head.weight.n;
    own.each([&](int r) {
        const LinearParameters& head = ranks_[at(r)].target->text.output_head;
        states[at(r)]                = core_.proposal_states(r, block, proposals);
        Tensor logits = own.work(r).alloc(DType::BF16, {std::int32_t(head.weight.n), proposals});
        ops::linear(states[at(r)], head.weight, logits, head.policy, own.work(r), own.stream(r));
        core_.offer_candidates(r, logits, r * std::int32_t(first_rows));
        greedy[at(r)] = static_cast<const ops::SamplingConfig*>(sampling_[at(r)].data);
    });
    core_.select({.proposals = proposals,
                  .anchor    = anchor,
                  .frontier  = frontier,
                  .drafts    = drafts,
                  .configs   = greedy},
                 states);
}

} // namespace ninfer::models::inkling2::draft
