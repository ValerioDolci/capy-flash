#pragma once

// The DFlash2 block drafter of Glimmer over the sequences of one or more lanes: the shared core
// (drafters/dflash2_core.h: context, layers, candidates and walk, on one or two ranks) with the
// Glimmer states, embedding and output head. Mathematics: the drafter checkpoint's (vLLM
// DFlash2DraftModel over the Glimmer target).
//
//   Context: the Text block outputs of five layers at the columns a call licensed, the pending
//   features, written by the forward through sink(), one column [s1 | s13 | s25 | s37 | s49]. In
//   arrears: they become context at the start of the next call.
//   Block (propose, K drafts): X = [e(anchor), e(mask) x K] at positions P..P+K, e the Text token
//   embedding without its norm. The unary scores of the candidates are the raw logits bf16(W_head
//   x) (glimmer_head without the multiplier and the soft cap), of every row of the head or, with a
//   screen of it, of the rows that the screen keeps (glimmer_head_screen_top16); the walk takes the
//   argmax, or a draw at a temperature with the noise the target's sampler adds at that position.
//   The block's width is the round's K + 1: the convolutions and the non-causal attention of a
//   column read the whole block, so the drafts of K depend on K.
//
// Rows: a round drafts for `rows` sequences at once, each with the K of the round, its own anchor,
// position and context. A row's drafts do not depend on the others.
//
// Lanes: each has its rings and its pending features. With one lane the pending features are the
// buffer the target's calls write (sink()); with several, that buffer is shared by the calls and
// each lane keeps the columns of its last round or of its ordinary steps in its own (pending()),
// which a round gathers by the device's row lanes. The caller counts the pending columns.
//
// The drafter owns its device state (rings, pending features, buffers) and its workspace; the
// caller owns the operands, the transport, the ordering with the target's forward and graphs.

#include "core/tensor.h"
#include "models/drafters/dflash2_core.h"
#include "models/glimmer/draft/config.h"
#include "models/glimmer/draft/parameters.h"
#include "models/glimmer/execution/forward.h"
#include "models/glimmer/execution/parameters.h"
#include "ninfer/ops/glimmer_head_screen.h"
#include "ninfer/ops/sampling.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ninfer::models::glimmer::draft {

// One rank's operands: its drafter geometry (shard_dflash2_config) and Parameters, the Text
// Parameters of the same rank (token embedding, output head), stream and device.
struct DFlash2Rank {
    const DFlash2Config* config         = nullptr;
    const DFlash2Parameters* parameters = nullptr;
    const execution::Parameters* target = nullptr;
    cudaStream_t stream                 = nullptr;
    int device                          = 0;
};

// The core's taps, and the drafter's own: "embed" [H, W], the block's input; "final" [H, K], the
// final norm of the proposals' columns; "logits" [V_r, K], the raw logits of each rank's vocabulary
// rows, by a drafter without a screen of the head.
using DraftTap = drafters::DraftTap;

// The most sequences of one round, and its most columns: rows (K + 1).
inline constexpr std::int32_t kMaxRows    = 4;
inline constexpr std::int32_t kMaxColumns = 16;

// With several lanes: the pending columns each keeps between the rounds that consume them.
inline constexpr std::int32_t kLaneColumns = 64;

// One round's proposals: `rows` sequences of `proposals` drafts each, rows (proposals + 1) at most
// kMaxColumns. Per rank, device I32: the anchors, their positions and the pending columns of each
// row [rows], at most `width` (the columns a row's materialization runs), the rows' lanes [rows]
// (no data with one lane) and the destination of the drafts, row b's from b proposals on. `draw`
// is each rank's device array of one configuration per row, the same on both ranks: at temperature
// <= 0 a row's proposals are its argmax, otherwise the selector's draw with the noise of the row's
// (seed, position) (CandidateDraw::SharedGumbel). `confidence` (no data: not asked for) is rank
// 0's destination of the proposals' confidence, two FP32 per proposal in the drafts' order: ln of
// the proposal's probability and the entropy of its 16 candidates (candidate_selector_path).
struct DFlash2Round {
    std::int32_t rows      = 1;
    std::int32_t proposals = 0;
    std::int32_t width     = 0;
    std::array<Tensor, 2> anchor, frontier, pending, lanes, drafts;
    std::array<const ops::SamplingConfig*, 2> draw{};
    Tensor confidence;
};

class DFlash2Drafter {
public:
    // `config` is the logical drafter config; `max_width` the widest call whose features the
    // drafter consumes (prefill blocks and verification calls), at least the block size; `lanes`
    // the sequences it holds a context of; `images` the state images it keeps room for
    // (save_image); with `head_screen` the candidates come through a screen of the output head,
    // built here. Every ring starts at zeros.
    DFlash2Drafter(const DFlash2Config& config, std::array<DFlash2Rank, 2> ranks, int width,
                   execution::ForwardCollectives collectives, std::int32_t max_width,
                   std::int32_t lanes = 1, std::uint32_t images = 0, bool head_screen = false);
    ~DFlash2Drafter();

    DFlash2Drafter(const DFlash2Drafter&)            = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    // The most drafts of one block (block size - 1).
    [[nodiscard]] std::uint32_t proposals() const noexcept { return config_.proposals(); }

    // Rank r's sink for a target call of `width` columns: the call writes its five states there,
    // for the append() or keep() that follows.
    [[nodiscard]] const execution::FeatureSink* sink(int rank, std::int32_t width);

    // Rank r's pending features, BF16 [5 H, columns, lanes]: columns [0, n) of a lane are the last
    // n positions fed to it that are not context yet. An ordinary step appends to them; with one
    // lane they are the sink's buffer.
    [[nodiscard]] Tensor pending(int rank) const;

    [[nodiscard]] std::int32_t pending_columns() const noexcept {
        return lanes_ > 1 ? kLaneColumns : max_width_;
    }

    // Eager: the features of the last call (`width` columns at positions first.., of lane `lane`)
    // become context.
    void append(std::int32_t lane, std::int32_t first, std::int32_t width);

    // Eager: the lane's first `count` pending columns, ending at position `frontier`, become
    // context.
    void catch_up(std::int32_t lane, std::int32_t frontier, std::int32_t count);

    // In a round (stream-ordered, capturable), every rank from its own device scalars: each row's
    // pending features become context at positions frontier - pending .., then its block of
    // `proposals` + 1 columns at the anchor's position `frontier` writes its proposals.
    void propose(const DFlash2Round& round);

    // In a round after the target's call of `width` columns per row: they become the pending
    // features of the rows' lanes (`columns` I32 [rows] = width). Nothing to do with one lane.
    void keep(const std::array<Tensor, 2>& lanes, const std::array<Tensor, 2>& columns,
              std::int32_t rows, std::int32_t width);

    // State image `image` of the context of lane `lane` a position-ordered resume cannot rebuild
    // (every layer's ring), on every rank; the lane's pending features are not part of it.
    void save_image(std::int32_t lane, std::uint32_t image);
    void restore_image(std::int32_t lane, std::uint32_t image);

    // Test observation (ProgramExecution::observation): every rank's context rings of `lane`
    // (K then V per layer, the first `frontier` ring slots at most, i.e. the live ring bytes)
    // followed by its first `pending_columns` pending feature columns, in host memory.
    [[nodiscard]] std::vector<std::uint8_t> snapshot(std::int32_t lane, std::uint32_t frontier,
                                                     std::int32_t pending_columns) const;

    // Device bytes per rank of the state (without images; with the head's screen when it has one)
    // and of the workspace of a drafter of rank geometry `rank` (shard_dflash2_config of `config`)
    // over `rows` output-head rows.
    [[nodiscard]] static std::size_t planned_bytes(const DFlash2Config& config,
                                                   const DFlash2Config& rank, std::int32_t rows,
                                                   std::int32_t max_width, std::int32_t lanes,
                                                   bool head_screen);

    // Device bytes per rank of one state image: every layer's ring.
    [[nodiscard]] static std::size_t image_bytes(const DFlash2Config& rank) {
        return drafters::DFlash2Core::image_bytes(rank);
    }

    // The merged candidates of the last one-row proposal of `proposals` drafts on `rank`: ids I32
    // [16, proposals] and their unary scores FP32 [16, proposals] (the raw logits), best first.
    [[nodiscard]] std::array<Tensor, 2> candidates(int rank, std::int32_t proposals) const {
        return core_.candidates(rank, proposals);
    }

    [[nodiscard]] std::size_t state_bytes() const noexcept { return core_.ranks().state_bytes(); }

    [[nodiscard]] std::size_t workspace_bytes() const noexcept {
        return core_.ranks().workspace_bytes();
    }

    // The tap of the next eager calls (null: none).
    void set_tap(DraftTap* tap) noexcept { core_.set_tap(tap); }

private:
    // An eager materialization of `width` columns of `features` ending at `frontier`.
    void materialize(std::int32_t lane, std::int32_t frontier, std::int32_t width,
                     const std::array<Tensor, 2>& features);

    DFlash2Config config_;
    std::array<DFlash2Rank, 2> ranks_;
    std::int32_t max_width_;
    std::int32_t lanes_;
    drafters::DFlash2Core core_;
    // Per rank: BF16 [5 H, max_width], the last call's five states of a column, contiguous; BF16
    // [5 H, columns, lanes], with one lane the same buffer; I32 [1], the columns of an eager
    // materialization.
    std::array<Tensor, 2> features_, pending_, count_;
    std::array<execution::FeatureSink, 2> sink_;
    bool head_screen_;
    std::array<ops::GlimmerHeadScreen, 2> screen_{}; // of each rank's vocabulary rows
};

} // namespace ninfer::models::glimmer::draft
