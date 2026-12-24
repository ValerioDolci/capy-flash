#pragma once

// The DFlash2 block drafter of Glimmer over the sequences of one or more lanes, at one device or
// split over two ranks: context in arrears, the blocks of up to four sequences in one non-causal
// forward of K + 1 columns each, the Text output head's top candidates over the vocabulary halves
// with one exchange, the candidate selector's walk. Mathematics: the drafter checkpoint's
// (vLLM DFlash2DraftModel over the Glimmer target); Ops: ninfer/ops/dflash2_draft.h, dspark_draft.h
// (norm + RoPE, context store), glimmer_draft.h (block attention over a sliding window, the rows'
// features and context by lane), glimmer_head.h (embedding gather, output head),
// candidate_selector.h.
//
//   Context (materialize): the Text block outputs of five layers at the columns a call licensed
//   (the pending features, written by the forward through sink(), one column [s1 | s13 | s25 | s37
//   | s49]) are projected (feature_projection) and normed (context_norm) into one context vector
//   per position; every layer projects it by its key|value rows, norms and rotates the keys and
//   stores them into its ring of `sliding_window` positions.
//   Block (propose, K drafts): X = [e(anchor), e(mask) x K] at positions P..P+K, e the Text token
//   embedding without its norm; per layer, around attention and MLP, the input norm, the kernel
//   projection of the normed input, its grouped dynamic convolution, the sublayer (query and
//   key|value, head norm + RoPE, attention of each column over its window of the ring and the
//   whole block, output projection; gate|up, SiLU product, down projection) and the output-side
//   convolution added to the residual; then the final norm of columns 1..K, their 16 best output
//   head rows by the raw logits bf16(W_head x) (no multiplier, no soft cap; the unary scores) and
//   the selector's walk from the anchor (scores = unary + predecessor/successor correction; per
//   step the argmax, or a draw at a temperature of the raw scores with the noise the target's
//   sampler adds at that position). The block's width is the round's K + 1: the convolutions and
//   the non-causal attention of a column read the whole block, so the drafts of K depend on K.
//
// Rows: a round drafts for `rows` sequences at once, each with the K of the round, its own anchor,
// position and context; every Op but the convolutions and the final norm runs over the columns of
// all of them together. No row reads another's columns, so a row's drafts do not depend on the
// others.
//
// Lanes: each has its rings and its pending features. With one lane the pending features are the
// buffer the target's calls write (sink()); with several, that buffer is shared by the calls and
// each lane keeps the columns of its last round or of its ordinary steps in its own (pending()),
// which a round gathers by the device's row lanes. The caller counts the pending columns.
//
// Tensor parallelism (width 2): every rank holds its heads and MLP half (row-parallel output and
// down projections, one all-reduce each), its ring of its KV heads, and the output head's
// vocabulary half; both ranks keep the identical residual. The candidates of the two halves meet
// in one FP32 all-reduce of the 16 best (value, id) pairs per column; both ranks then walk the same
// candidates and write the same drafts.
//
// The drafter owns its device state (rings, pending features, buffers) and its workspace; the
// caller owns the operands, the transport, the ordering with the target's forward and graphs.

#include "core/arena.h"
#include "core/tensor.h"
#include "models/glimmer/draft/config.h"
#include "models/glimmer/draft/parameters.h"
#include "models/glimmer/execution/forward.h"
#include "models/glimmer/execution/parameters.h"
#include "ninfer/ops/sampling.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>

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

// Taps of an eagerly executing drafter (a test driver's dumps; never inside a captured round).
// capture() receives rank `rank`'s BF16 value with that rank's device current, read on `stream`:
// "context" and "context_normed" [H, width] of a materialization (after the feature projection,
// after the context norm); "embed" [H, W], the block's input; per layer `layer`
// "attention_conv_input" (the convolved normed input), "attention" (after the output projection),
// "attention_residual" (after the output-side convolution added), "mlp_conv_input", "mlp" (after
// the down projection) and "residual" (the layer's output), each [H, W]; then "final" [H, K], the
// final norm of the proposals' columns, and "logits" [V_r, K], the raw logits of each rank's
// vocabulary rows. The replicated values come from rank 0 only; `layer` is -1 outside the layers.
class DraftTap {
public:
    virtual ~DraftTap()                       = default;
    virtual void capture(std::string_view stage, std::int32_t layer, int rank, const Tensor& value,
                         cudaStream_t stream) = 0;
};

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
// (seed, position) (CandidateDraw::SharedGumbel). `leads` (no data: not asked for) is rank 0's
// destination of the proposals' leads, FP32 in the drafts' order: how far the draw's score of a
// proposal lies above its best rival's (candidate_selector_path).
struct DFlash2Round {
    std::int32_t rows      = 1;
    std::int32_t proposals = 0;
    std::int32_t width     = 0;
    std::array<Tensor, 2> anchor, frontier, pending, lanes, drafts;
    std::array<const ops::SamplingConfig*, 2> draw{};
    Tensor leads;
};

class DFlash2Drafter {
public:
    // `config` is the logical drafter config; `max_width` the widest call whose features the
    // drafter consumes (prefill blocks and verification calls), at least the block size; `lanes`
    // the sequences it holds a context of; `images` the state images it keeps room for
    // (save_image). Every ring starts at zeros.
    DFlash2Drafter(const DFlash2Config& config, std::array<DFlash2Rank, 2> ranks, int width,
                   execution::ForwardCollectives collectives, std::int32_t max_width,
                   std::int32_t lanes = 1, std::uint32_t images = 0);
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

    // Device bytes per rank of the state (without images) and of the workspace of a drafter of rank
    // geometry `rank` (shard_dflash2_config of `config`) over `rows` output-head rows.
    [[nodiscard]] static std::size_t planned_bytes(const DFlash2Config& config,
                                                   const DFlash2Config& rank, std::int32_t rows,
                                                   std::int32_t max_width, std::int32_t lanes);
    // Device bytes per rank of one state image: every layer's ring.
    [[nodiscard]] static std::size_t image_bytes(const DFlash2Config& rank);

    // The merged candidates of the last one-row proposal of `proposals` drafts on `rank`: ids I32
    // [16, proposals] and their unary scores FP32 [16, proposals] (the raw logits), best first.
    [[nodiscard]] std::array<Tensor, 2> candidates(int rank, std::int32_t proposals) const;

    [[nodiscard]] std::size_t state_bytes() const noexcept { return state_bytes_; }

    [[nodiscard]] std::size_t workspace_bytes() const noexcept { return workspace_bytes_; }

    // The tap of the next eager calls (null: none).
    void set_tap(DraftTap* tap) noexcept { tap_ = tap; }

private:
    struct Rank;

    template <class Body>
    void each(Body&& body);

    // Context from `features` (BF16 [5 H, width rows], row b's columns from b width on): the first
    // count[b] of a row, ending at frontier[b], in the rings of the rows' `lanes`, or without them
    // one row in those of `lane`.
    struct Arrears {
        std::int32_t rows = 1, width = 0, lane = 0;
        std::array<Tensor, 2> features, frontier, count, lanes;
    };

    void materialize(const Arrears& arrears);
    // An eager materialization of `width` columns of `features` ending at `frontier`.
    void materialize_lane(std::int32_t lane, std::int32_t frontier, std::int32_t width,
                          const std::array<Tensor, 2>& features);
    void copy_image(std::int32_t lane, std::uint32_t image, bool save);
    // The row-parallel projection of `x` by every rank's `weight` into `out` (BF16 [H, W]).
    void project_rows(const std::array<Tensor, 2>& x, std::array<const LinearParameters*, 2> weight,
                      std::array<Tensor, 2>& out);

    DFlash2Config config_;
    std::array<DFlash2Rank, 2> ranks_;
    int width_;
    execution::ForwardCollectives tp_;
    std::int32_t max_width_;
    std::int32_t lanes_;
    std::array<std::unique_ptr<Rank>, 2> rank_;
    std::size_t state_bytes_ = 0, workspace_bytes_ = 0;
    DraftTap* tap_ = nullptr;

    // Hands the tap rank r's value (replicated values: rank 0's only, unless `every_rank`).
    void tap(std::string_view stage, std::int32_t layer, int r, const Tensor& value,
             bool every_rank = false);
};

} // namespace ninfer::models::glimmer::draft
