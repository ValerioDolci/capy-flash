#pragma once

// One speculative verification round of Glimmer over B sequences (rows), at one device or at
// tensor-parallel width 2, replayed from one CUDA Graph that spans both devices. Every row
// verifies its own drafts at its own position; the round has one K, and each row its true extent:
//
//   1. one host-to-device copy of the ingress record per rank (per row: anchor, frontier, extent P,
//      the drafter's pending columns and sampling configuration, drafts)
//   2. with a drafter, every rank's drafter materializes the rows' pending context and writes their
//      K proposals over the record's drafts
//   3. speculative_prepare_verify_inputs over the physical width K: per row ids [anchor, d1..dK] at
//      the consecutive positions frontier .. frontier + K (columns past P carry drafts that
//      acceptance never reads)
//   4. one forward of B rows of T = K + 1 columns, over the lanes of KvState::rows(), with the
//      capped FP32 logits of every column, each rank's rows of them on that rank; its features
//      become the rows' pending ones
//   5. the argmax of every column (glimmer_argmax.h over the capped logits, the decode step's
//      choice; at tp 2 the ranks exchange their best rows, not the logits), then on rank 0
//      speculative_accept_greedy_drafts over each row's true extent P: the longest draft prefix
//      equal to the argmax, then the correction (or the bonus)
//   6. one device-to-host copy of the egress record (licensed tokens and counts) on rank 0
//
// The acceptance runs on greedy SamplingConfigs without penalties or mask, whose route decides
// from the argmax tokens alone (speculative_round.h); its logits operand is the words of rank 0's
// capped FP32 logits viewed as BF16 (at tp 2 its half of the rows: twice as many words, a whole
// vocabulary), which that route does not read. So every choice is the FP32 argmax of the decode
// step, without a BF16 rounding of the logits.
//
// After a round the state holds exactly the committed tokens: the local rings because they hold
// window + kKvStateMaxDrafts positions (state/kv_state.h), the global K/V because positions past
// the frontier are rewritten before they are read. The correction is the next round's anchor, not
// yet executed, as after an ordinary decode step. At tp 2 every column's logits are those of a
// decode step at its position, bit for bit: the forward's Ops give each column the same bits up to
// 16 columns, whatever the other columns are (kMaxWidth, B (K + 1) at most). At tp 1 the NVFP4
// shapes do not: a near tie can resolve otherwise than in a decode step.
//
// A round of one row can also run in two halves with a graph each, so that the host chooses how
// many drafts are verified once it knows how sure the drafter is of them: DraftRound is step 2 and
// returns the drafts with the drafter's confidence in each, then a VerifyRound of the chosen width
// that takes its drafts from the ingress record is the rest.
//
// The round owns its device buffers, records and graph; the caller owns the forward's operands
// (Parameters, state, workspace, streams), the logits, the transport (PeerEvents, the mailbox wide
// enough for the round's exchanges, the bridge), and launches only after the streams are idle.

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/tensor.h"
#include "models/glimmer/config.h"
#include "models/glimmer/draft/dflash2.h"
#include "models/glimmer/execution/forward.h"
#include "models/glimmer/program/speculative/shape.h"
#include "models/glimmer/program/speculative/width.h"
#include "models/glimmer/state/kv_state.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/types.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <functional>
#include <memory>

namespace ninfer::models::glimmer::speculative {

inline constexpr std::uint32_t kMaxDrafts = kKvStateMaxDrafts;
static_assert(kMaxWidth == kMaxDrafts + 1 && kMaxWidth == std::uint32_t(draft::kMaxColumns) &&
              kMaxRows == std::uint32_t(draft::kMaxRows));
static_assert(kMaxDrafts <= kMaximumDraftPositions,
              "RuntimeStats counts acceptance at every draft position");

// Host-to-device record of one round, copied whole to every rank: per row, then the drafts.
struct VerifyIngress {
    std::array<TokenId, kMaxRows> anchor{};        // the last committed token, not yet executed
    std::array<std::int32_t, kMaxRows> frontier{}; // its position: the tokens the state holds
    std::array<std::int32_t, kMaxRows> extent{};   // drafts to verify, 0 .. K
    std::array<std::int32_t, kMaxRows> pending{};  // the drafter's pending columns, 0 .. K + 1
    std::array<TokenId, kMaxWidth> drafts{};       // row b's K from b K on
    // How the drafter draws a row's proposals (DFlash2Round::draw); it does not touch acceptance.
    std::array<ops::SamplingConfig, kMaxRows> proposal{};
};

// Device-to-host record of one round (rank 0).
struct VerifyEgress {
    // Row b's K + 1 from b (K + 1) on: the accepted drafts, then the correction or bonus.
    std::array<TokenId, kMaxWidth> licensed{};
    std::array<std::int32_t, kMaxRows> count{}; // licensed tokens: accepted + 1
    std::array<std::int32_t, kMaxRows> accepted{};
    std::array<TokenId, kMaxWidth> drafts{}; // the drafts verified (or proposed), as ingress'
};

// One rank's operands of the round's forward (forward.h ForwardRank, without the per-call ones).
struct RoundRank {
    const TextConfig* config                = nullptr;
    const execution::Parameters* parameters = nullptr;
    WorkspaceArena* work                    = nullptr;
    cudaStream_t stream                     = nullptr;
    int device                              = 0;
    const KvState* state                    = nullptr;
};

// A body of work over the ranks' streams, run eagerly or replayed from one CUDA Graph that spans
// both devices, captured on first use.
class RankGraph {
public:
    RankGraph(std::array<RoundRank, 2> ranks, int width, const DecodeGraphPeerBridge* bridge)
        : ranks_(ranks), width_(width), bridge_(bridge) {}

    // Runs the body after the streams' earlier work and waits for it.
    void run(const std::function<void()>& body, bool graph);
    // Nodes of the captured graph over both devices (0 before the first capture).
    [[nodiscard]] std::size_t nodes() const;

private:
    void synchronize() const;

    std::array<RoundRank, 2> ranks_;
    int width_;
    const DecodeGraphPeerBridge* bridge_;
    DecodeGraphDefinition definition_;
    DecodeGraphExecutable graph_;
};

// Device-to-host record of a DraftRound (rank 0).
struct DraftEgress {
    std::array<TokenId, kMaxWidth> drafts{};
    std::array<DraftConfidence, kMaxWidth> confidence{}; // DFlash2Round::confidence
};

// The drafter's half of a round of one row: the ingress record (without drafts) to every rank, the
// row's pending features into context, one block of `drafts` proposals, and the egress record. It
// takes up to `pending` pending columns, so it follows a verification of any width up to that.
class DraftRound {
public:
    DraftRound(std::array<RoundRank, 2> ranks, int width, const DecodeGraphPeerBridge* bridge,
               std::uint32_t drafts, std::uint32_t pending, draft::DFlash2Drafter& drafter);
    ~DraftRound();

    DraftRound(const DraftRound&)            = delete;
    DraftRound& operator=(const DraftRound&) = delete;

    [[nodiscard]] std::uint32_t drafts() const noexcept { return drafts_; }

    [[nodiscard]] VerifyIngress& ingress() noexcept;
    [[nodiscard]] const DraftEgress& egress() const noexcept;
    void launch(bool graph);

    [[nodiscard]] std::size_t graph_nodes() const { return graph_.nodes(); }

private:
    void body();

    std::array<RoundRank, 2> ranks_;
    int width_;
    std::uint32_t drafts_, pending_;
    draft::DFlash2Drafter& drafter_;
    std::array<std::unique_ptr<DeviceBuffer>, 2> record_;
    std::unique_ptr<DeviceBuffer> egress_;
    std::unique_ptr<PinnedHostBuffer> host_;
    RankGraph graph_;
};

// Where a VerifyRound's drafts come from: its drafter in the round, or the ingress record.
enum class Drafts : std::uint8_t { Proposed, Given };

class VerifyRound {
public:
    // A round of `rows` (1 .. kMaxRows) rows of `drafts` (1 .. kMaxDrafts) each, rows (drafts + 1)
    // at most kMaxWidth, over `width` ranks. `bounds` are the bounds the ranks' workspace was
    // planned for (forward_workspace_bytes): calls of at least that many columns and logit columns.
    // `logits`: every rank's FP32 memory of at least that many columns of its rows of the padded
    // vocabulary. At tp 2 `bridge` orders the launches of the two-device graph. `drafter`
    // (optional) takes the forward's features and, with Drafts::Proposed, proposes the drafts in
    // the round.
    VerifyRound(const TextConfig& config, std::array<RoundRank, 2> ranks, int width,
                execution::ForwardCollectives collectives, const DecodeGraphPeerBridge* bridge,
                std::uint32_t rows, std::uint32_t drafts, execution::ForwardBounds bounds,
                std::array<void*, 2> logits, draft::DFlash2Drafter* drafter = nullptr,
                Drafts source = Drafts::Proposed);
    ~VerifyRound();

    VerifyRound(const VerifyRound&)            = delete;
    VerifyRound& operator=(const VerifyRound&) = delete;

    [[nodiscard]] std::uint32_t drafts() const noexcept { return drafts_; }

    // The record the next round reads (pinned host memory).
    [[nodiscard]] VerifyIngress& ingress() noexcept;
    // The record the last round wrote, valid after launch() returns.
    [[nodiscard]] const VerifyEgress& egress() const noexcept;

    // Every rank's rows of the capped FP32 logits [Vp, B (K + 1)] of the last round, rank 0's
    // first (column b (K + 1) + j is row b's at position frontier + j): the values a decode step's
    // Host sampler reads.
    [[nodiscard]] const std::array<Tensor, 2>& logits() const noexcept { return logits_; }

    // Runs one round from ingress() over the rows' lanes in KvState::rows() and waits for it. Then
    // the K + 1 columns of every row are its lane's pending features, of which the caller keeps
    // the licensed ones. `graph`: replays the round's graph,
    // capturing it on first use (the positions are read on the device, so it replays at any
    // frontier); otherwise runs the same work eagerly.
    void launch(bool graph);

    // Nodes of the captured graph over both devices (0 before the first capture).
    [[nodiscard]] std::size_t graph_nodes() const { return graph_.nodes(); }

private:
    struct Rank;

    void body();
    // The argmax of every column over both ranks' rows of the logits, on rank 0.
    void choose(Tensor& targets);

    [[nodiscard]] cudaStream_t stream(int r) const { return ranks_[std::size_t(r)].stream; }

    const TextConfig& config_;
    std::array<RoundRank, 2> ranks_;
    int width_;
    execution::ForwardCollectives collectives_;
    std::uint32_t rows_;
    std::uint32_t drafts_;
    execution::ForwardBounds bounds_;
    draft::DFlash2Drafter* drafter_;
    Drafts source_;
    std::array<std::unique_ptr<Rank>, 2> rank_;
    std::unique_ptr<PinnedHostBuffer> host_;
    std::unique_ptr<WorkspaceArena> accept_work_;
    std::array<Tensor, 2> logits_;
    RankGraph graph_;
};

} // namespace ninfer::models::glimmer::speculative
