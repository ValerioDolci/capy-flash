#include "models/glimmer/draft/dflash2.h"

#include "ninfer/ops/glimmer_draft.h"
#include "ninfer/ops/glimmer_head.h"
#include "ninfer/ops/glimmer_head_screen.h"
#include "ninfer/ops/scatter.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace ninfer::models::glimmer::draft {
namespace {

using drafters::at;

// The pending columns of every lane beside the sink's buffer (which holds one lane's).
[[nodiscard]] std::int32_t kept_lanes(std::int32_t lanes) { return lanes > 1 ? lanes : 0; }

// With several lanes a round draws up to kMaxRows blocks and gathers its rows' pending columns.
[[nodiscard]] drafters::DFlash2Extents extents_of(const DFlash2Config& config,
                                                  std::int32_t head_rows, std::int32_t max_width,
                                                  std::int32_t lanes, std::uint32_t images,
                                                  bool head_screen) {
    const bool several                = lanes > 1;
    constexpr std::int32_t kProposals = kMaxColumns - 1;
    const std::size_t head_bytes =
        head_screen ? ops::glimmer_head_screen_workspace_bytes(head_rows, kProposals)
                    : std::size_t(head_rows) * kProposals * 2 +
                          ops::glimmer_head_workspace_bytes(head_rows, 1, kProposals);
    return {.attention       = drafters::BlockAttention::ByLanes,
            .rows            = several ? kMaxRows : 1,
            .columns         = kMaxColumns,
            .context_columns = several ? std::max(max_width, kLaneColumns) : max_width,
            .lanes           = lanes,
            .images          = images,
            .context_bytes   = several ? config.feature_width() * kMaxColumns * 2 : 0,
            .head_bytes      = head_bytes};
}

[[nodiscard]] drafters::DFlash2CoreRank core_rank(const DFlash2Rank& rank) {
    return {rank.config, rank.parameters, {rank.stream, rank.device}};
}

// The I32 words of a rank's screen of the output head.
[[nodiscard]] std::int32_t screen_words(std::int32_t head_rows) {
    return static_cast<std::int32_t>((ops::glimmer_head_screen_bytes(head_rows) + 3) / 4);
}

// The Text token embedding without its norm.
void embed(const DFlash2Rank& rank, const Tensor& id, float eps, Tensor& column) {
    const execution::EmbeddingParameters& e = rank.target->text.embedding;
    ops::glimmer_embedding_nvfp4(id, e.table, e.global_scale, false, eps, column, rank.stream);
}

} // namespace

DFlash2Drafter::DFlash2Drafter(const DFlash2Config& config, std::array<DFlash2Rank, 2> ranks,
                               int width, execution::ForwardCollectives collectives,
                               std::int32_t max_width, std::int32_t lanes, std::uint32_t images,
                               bool head_screen)
    : config_(config), ranks_(drafters::with_targets(ranks, width)), max_width_(max_width),
      lanes_(lanes), core_(config, {core_rank(ranks[0]), core_rank(ranks[1])}, width,
                           {collectives.execution, collectives.events},
                           extents_of(config, ranks[0].target->text.head_rows, max_width, lanes,
                                      images, head_screen),
                           [&](int r, const Tensor& id, WorkspaceArena&, Tensor& column) {
                               embed(ranks_[at(r)], id, config.rms_norm_eps, column);
                           }),
      head_screen_(head_screen) {
    if (max_width < std::int32_t(config.block_size) ||
        config.block_size > std::uint32_t(kMaxColumns)) {
        throw std::invalid_argument("Glimmer DFlash2 drafter: unsupported geometry or bounds");
    }
    const auto F = static_cast<std::int32_t>(config.feature_width());
    core_.ranks().each([&](int r) {
        drafters::Ranks& own = core_.ranks();
        features_[at(r)]     = own.buffer(r, DType::BF16, {F, max_width});
        pending_[at(r)]      = lanes > 1
                                   ? own.buffer(r, DType::BF16, {F, kLaneColumns, kept_lanes(lanes)})
                                   : features_[at(r)];
        count_[at(r)]        = own.buffer(r, DType::I32, {1});
        if (head_screen) {
            const execution::TextParameters& text = ranks_[at(r)].target->text;
            const Tensor storage = own.buffer(r, DType::I32, {screen_words(text.head_rows)});
            screen_[at(r)]       = ops::glimmer_head_screen_build(text.output_head.weight,
                                                                  text.valid_rows, storage.data);
        }
    });
}

DFlash2Drafter::~DFlash2Drafter() = default;

std::size_t DFlash2Drafter::planned_bytes(const DFlash2Config& config, const DFlash2Config& rank,
                                          std::int32_t rows, std::int32_t max_width,
                                          std::int32_t lanes, bool head_screen) {
    const std::size_t columns =
        std::size_t(max_width) + std::size_t(kLaneColumns) * std::size_t(kept_lanes(lanes));
    const std::size_t screen = head_screen ? std::size_t(screen_words(rows)) * 4 : 0;
    return config.feature_width() * 2 * columns + 4 + screen +
           drafters::DFlash2Core::planned_bytes(
               config, rank, extents_of(config, rows, max_width, lanes, 0, head_screen));
}

const execution::FeatureSink* DFlash2Drafter::sink(int rank, std::int32_t width) {
    if (width <= 0 || width > max_width_) {
        throw std::invalid_argument("Glimmer DFlash2 drafter: sink wider than planned");
    }
    sink_[at(rank)] = {
        std::vector<std::uint32_t>(config_.feature_layers.begin(), config_.feature_layers.end()),
        features_[at(rank)].slice(1, 0, width)};
    return &sink_[at(rank)];
}

Tensor DFlash2Drafter::pending(int rank) const {
    const Tensor& t = pending_[at(rank)];
    return Tensor(t.data, DType::BF16, {t.ne[0], t.ne[1], lanes_});
}

void DFlash2Drafter::materialize(std::int32_t lane, std::int32_t frontier, std::int32_t width,
                                 const std::array<Tensor, 2>& features) {
    const std::array<Tensor, 2> end = core_.eager_frontier(frontier);
    core_.ranks().write_word(count_, width);
    core_.store_context(
        {.width = width, .lane = lane, .features = features, .frontier = end, .count = count_});
    core_.ranks().synchronize();
}

void DFlash2Drafter::append(std::int32_t lane, std::int32_t first, std::int32_t width) {
    if (width <= 0 || width > max_width_) {
        throw std::invalid_argument("Glimmer DFlash2 drafter: append wider than planned");
    }
    std::array<Tensor, 2> features;
    for (int r = 0; r < core_.ranks().width(); ++r) {
        features[at(r)] = features_[at(r)].slice(1, 0, width);
    }
    materialize(lane, first + width, width, features);
}

void DFlash2Drafter::catch_up(std::int32_t lane, std::int32_t frontier, std::int32_t count) {
    if (count <= 0 || count > pending_columns() || count > frontier || lane < 0 || lane >= lanes_) {
        throw std::invalid_argument("Glimmer DFlash2 drafter: pending columns out of range");
    }
    std::array<Tensor, 2> features;
    for (int r = 0; r < core_.ranks().width(); ++r) {
        features[at(r)] = pending(r).slice(2, lane, 1).slice(1, 0, count);
    }
    materialize(lane, frontier, count, features);
}

void DFlash2Drafter::keep(const std::array<Tensor, 2>& lanes, const std::array<Tensor, 2>& columns,
                          std::int32_t rows, std::int32_t width) {
    if (lanes_ == 1) { return; }
    if (rows < 1 || width < 1 || rows * width > max_width_ || width > kLaneColumns) {
        throw std::invalid_argument("Glimmer DFlash2 drafter: a call wider than planned");
    }
    core_.ranks().each([&](int r) {
        const Tensor& features = features_[at(r)];
        const Tensor source(features.data, DType::BF16, {features.ne[0], width, rows});
        Tensor kept = pending(r);
        ops::scatter_bf16_batch(source, lanes[at(r)], columns[at(r)], kept,
                                core_.ranks().stream(r));
    });
}

void DFlash2Drafter::save_image(std::int32_t lane, std::uint32_t image) {
    core_.copy_image(lane, image, true);
}

void DFlash2Drafter::restore_image(std::int32_t lane, std::uint32_t image) {
    core_.copy_image(lane, image, false);
}

std::vector<std::uint8_t> DFlash2Drafter::snapshot(std::int32_t lane, std::uint32_t frontier,
                                                   std::int32_t pending_columns) const {
    if (lane < 0 || lane >= lanes_ || pending_columns < 0 ||
        pending_columns > this->pending_columns()) {
        throw std::invalid_argument("Glimmer DFlash2 drafter: snapshot out of range");
    }
    const std::int32_t live =
        static_cast<std::int32_t>(std::min<std::uint32_t>(frontier, config_.sliding_window));
    std::vector<std::uint8_t> out;
    core_.ranks().each([&](int r) {
        const std::vector<std::uint8_t> rings = core_.lane_ring_bytes(r, lane, live);
        out.insert(out.end(), rings.begin(), rings.end());
        if (pending_columns == 0) { return; }
        CUDA_CHECK(cudaStreamSynchronize(core_.ranks().stream(r)));
        const Tensor all         = pending(r);
        const Tensor features    = lanes_ == 1 ? all.slice(1, 0, pending_columns)
                                               : all.slice(2, lane, 1).slice(1, 0, pending_columns);
        const std::size_t offset = out.size();
        out.resize(offset + features.bytes());
        CUDA_CHECK(cudaMemcpy(out.data() + offset, features.data, features.bytes(),
                              cudaMemcpyDeviceToHost));
    });
    return out;
}

void DFlash2Drafter::propose(const DFlash2Round& round) {
    // Each row's block: the anchor and one mask column per proposal.
    const std::int32_t rows = round.rows, K = round.proposals, W = K + 1;
    if (K < 1 || K > std::int32_t(config_.proposals()) || rows < 1 || rows > kMaxRows ||
        rows > lanes_ || rows * W > kMaxColumns) {
        throw std::invalid_argument("Glimmer DFlash2 drafter: proposals out of range");
    }
    const bool by_row = lanes_ > 1;
    if (round.width <= 0 || round.width > pending_columns() ||
        (by_row && rows * round.width > kMaxColumns)) {
        throw std::invalid_argument("Glimmer DFlash2 drafter: pending width out of range");
    }
    const drafters::Ranks& own = core_.ranks();
    own.reset();
    {
        drafters::DFlash2Context context{
            .rows = rows, .width = round.width, .frontier = round.frontier, .count = round.pending};
        drafters::DFlash2Core::Scopes held;
        core_.open(held);
        own.each([&](int r) {
            if (!by_row) {
                context.features[at(r)] = features_[at(r)].slice(1, 0, round.width);
                return;
            }
            const auto F         = features_[at(r)].ne[0];
            context.lanes[at(r)] = round.lanes[at(r)];
            Tensor gathered      = own.work(r).alloc(DType::BF16, {F, round.width, rows});
            ops::glimmer_gather_columns(pending(r), round.lanes[at(r)], round.pending[at(r)],
                                        gathered, own.stream(r));
            context.features[at(r)] = gathered.view({F, rows * round.width});
        });
        core_.store_context(context);
    }

    drafters::DFlash2Blocks blocks{.rows = rows, .width = W, .frontier = round.frontier};
    if (by_row) { blocks.lanes = round.lanes; }
    core_.begin_blocks(blocks);
    own.each([&](int r) {
        for (std::int32_t b = 0; b < rows; ++b) {
            Tensor column = blocks.anchor(r, b);
            embed(ranks_[at(r)], round.anchor[at(r)].slice(0, b, 1), config_.rms_norm_eps, column);
        }
        core_.tap("embed", -1, r, blocks.residual[at(r)]);
    });
    core_.run_layers(blocks);

    // The candidates of every rank's vocabulary rows by the raw logits.
    std::array<Tensor, 2> states;
    const auto first_rows = ranks_[0].target->text.head_rows;
    own.each([&](int r) {
        const execution::TextParameters& text = ranks_[at(r)].target->text;
        states[at(r)]                         = core_.proposal_states(r, blocks, K);
        core_.tap("final", -1, r, states[at(r)]);
        if (head_screen_) {
            Tensor best = core_.candidate_slots(r, rows * K);
            ops::glimmer_head_screen_top16(screen_[at(r)], states[at(r)], r * first_rows, r, best,
                                           own.work(r), own.stream(r));
            return;
        }
        Tensor logits = own.work(r).alloc(DType::BF16, {text.head_rows, rows * K});
        const ops::GlimmerHeadParams raw{.multiplier = 1.0F,
                                         .softcap    = 0.0F,
                                         .valid_rows = text.valid_rows,
                                         .epilogue   = ops::GlimmerHeadEpilogue::RawBf16};
        ops::glimmer_head(states[at(r)], text.output_head.weight, raw, own.work(r), logits,
                          own.stream(r));
        core_.tap("logits", -1, r, logits, true);
        core_.offer_candidates(r, logits, r * first_rows);
    });
    core_.select({.rows       = rows,
                  .proposals  = K,
                  .anchor     = round.anchor,
                  .frontier   = round.frontier,
                  .drafts     = round.drafts,
                  .confidence = round.confidence,
                  .configs    = round.draw,
                  .draw       = ops::CandidateDraw::SharedGumbel},
                 states);
}

} // namespace ninfer::models::glimmer::draft
