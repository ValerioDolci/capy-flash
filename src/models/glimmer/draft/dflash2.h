#pragma once

// The DFlash2 block drafter of Glimmer over one sequence, at one device or split over two ranks:
// context in arrears, the block in one non-causal forward of K + 1 columns, the Text output head's
// top candidates over the vocabulary halves with one exchange, the candidate selector's greedy
// walk. Mathematics: the drafter checkpoint's (vLLM DFlash2DraftModel over the Glimmer target);
// Ops: ninfer/ops/dflash2_draft.h, dspark_draft.h (norm + RoPE, context store), glimmer_draft.h
// (block attention over a sliding window), glimmer_head.h (embedding gather, output head),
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
//   the selector's walk from the anchor (scores = unary + predecessor/successor correction; argmax
//   per step). The block's width is the round's K + 1: the convolutions and the non-causal
//   attention of a column read the whole block, so the drafts of K depend on K.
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

class DFlash2Drafter {
public:
    // `config` is the logical drafter config; `max_width` the widest call whose features the
    // drafter consumes (prefill blocks and verification calls), at least the block size.
    DFlash2Drafter(const DFlash2Config& config, std::array<DFlash2Rank, 2> ranks, int width,
                   execution::ForwardCollectives collectives, std::int32_t max_width,
                   bool with_image = false);
    ~DFlash2Drafter();

    DFlash2Drafter(const DFlash2Drafter&)            = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    // The most drafts of one block (block size - 1).
    [[nodiscard]] std::uint32_t proposals() const noexcept { return config_.proposals(); }

    // Rank r's sink for a target call of `width` columns: the call writes its five states into
    // the pending features, which the next materialization consumes.
    [[nodiscard]] const execution::FeatureSink* sink(int rank, std::int32_t width);

    // Eager: the pending features of the last call (`width` columns at positions first..) become
    // context; then nothing is pending.
    void append(std::int32_t first, std::int32_t width);

    // In a round (stream-ordered, capturable), every rank from its own device scalars: the pending
    // features of the last call (count = the last commit()) become context at positions
    // frontier - count .., then the block of `proposals` + 1 columns (1 .. block size - 1
    // proposals) at the anchor's position `frontier` writes the proposals into drafts (I32
    // [>= proposals] per rank). `width` is the width of the call whose features are pending.
    void propose(const std::array<Tensor, 2>& anchor, const std::array<Tensor, 2>& frontier,
                 const std::array<Tensor, 2>& drafts, std::int32_t width, std::int32_t proposals);

    // In a round after acceptance: the last call licensed `count` (I32 [1] per rank) columns.
    void commit(const std::array<Tensor, 2>& count);

    // The anchor image of the context a position-ordered resume cannot rebuild (every layer's
    // ring), on every rank; restore_image leaves nothing pending.
    void save_image();
    void restore_image();
    // Nothing pending: the next round materializes no context (a new sequence or a resume).
    void clear_pending();
    // Eager: the pending features of the last round (a call of `width` columns, the device's
    // pending count of them, ending at position `frontier`) become context; then none is pending.
    void catch_up(std::int32_t frontier, std::int32_t width);

    // Device bytes per rank of the state (with the image when `image`) and of the workspace of a
    // drafter of rank geometry `rank` (shard_dflash2_config of `config`) over `rows` output-head
    // rows.
    [[nodiscard]] static std::size_t planned_bytes(const DFlash2Config& config,
                                                   const DFlash2Config& rank, std::int32_t rows,
                                                   std::int32_t max_width, bool image);

    // The merged candidates of the last proposal of `proposals` drafts on `rank`: ids I32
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

    void materialize(const std::array<Tensor, 2>& frontier, std::int32_t width);
    void copy_image(bool save);
    // The row-parallel projection of `x` by every rank's `weight` into `out` (BF16 [H, W]).
    void project_rows(const std::array<Tensor, 2>& x, std::array<const LinearParameters*, 2> weight,
                      std::array<Tensor, 2>& out);

    DFlash2Config config_;
    std::array<DFlash2Rank, 2> ranks_;
    int width_;
    execution::ForwardCollectives tp_;
    std::int32_t max_width_;
    std::array<std::unique_ptr<Rank>, 2> rank_;
    std::size_t state_bytes_ = 0, workspace_bytes_ = 0;
    DraftTap* tap_ = nullptr;

    // Hands the tap rank r's value (replicated values: rank 0's only, unless `every_rank`).
    void tap(std::string_view stage, std::int32_t layer, int r, const Tensor& value,
             bool every_rank = false);
};

} // namespace ninfer::models::glimmer::draft
