#pragma once

// The computation of the DFlash2 block drafter that its families share, on one or two ranks: the
// context rings, the block's layers, the proposals' candidates and the selector's walk. A family's
// drafter owns one and composes a round from its steps; what is the family's own (the target states
// and where they wait, the token embedding, the output head, the round's scalars) happens between
// them. Ops: ninfer/ops/dflash2_draft.h, dspark_draft.h, glimmer_draft.h, candidate_selector.h.
//
//   store_context: the target's states of the columns a call licensed, one column [s0 | s1 | ..],
//     are projected (feature_projection) and normed (context_norm) into one context vector per
//     position; every layer projects it by its key|value rows, norms and rotates the keys and
//     stores them into its ring of `sliding_window` positions.
//   begin_blocks: B blocks of W columns at positions P..P+W-1, columns 1..W-1 the mask token's
//     embedding; the family embeds the anchors into column 0 of each (DFlash2Blocks::anchor).
//   run_layers: per layer, around attention and MLP, the input norm, the kernel projection of the
//     normed input, its grouped dynamic convolution, the sublayer (query, key and value rows, head
//     norm + RoPE, attention of each column over its window of the ring and the whole block, output
//     projection; gate|up, SiLU product, down projection) and the output-side convolution added to
//     the residual.
//   proposal_states: the final norm of columns 1..K of each block, which the family's head turns
//     into BF16 logits (the unary scores).
//   offer_candidates or candidate_slots, select: the 16 best rows of every rank's logits,
//     exchanged, and the walk of the selector from the anchor (scores = unary +
//     predecessor/successor correction).
//
// Every step but the convolutions and the norms before them runs over the columns of all blocks
// together. No block reads another's columns.
//
// Tensor parallelism (width 2): every rank holds its heads and MLP half (row-parallel output and
// down projections, one all-reduce each), its ring of its KV heads and the output head's vocabulary
// half; both ranks keep the identical residual. The candidates of the two halves meet in one FP32
// all-reduce of the 16 best (value, id) pairs per column; both ranks then walk the same candidates
// and write the same drafts.
//
// Every step is stream ordered and capturable; the caller owns the ordering with the target's
// forward and the graphs.

#include "core/arena.h"
#include "core/tensor.h"
#include "models/drafters/dflash2_config.h"
#include "models/drafters/dflash2_operands.h"
#include "models/drafters/ranks.h"
#include "ninfer/ops/candidate_selector.h"
#include "ninfer/ops/dspark_draft.h"
#include "ninfer/ops/sampling.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::drafters {

// The Op of the block's attention over the ring.
enum class BlockAttention : std::uint8_t {
    Single,  // sliding_block_attention: one block of at most 8 columns
    ByLanes, // glimmer_sliding_block_attention: blocks of up to 16 columns, each on its lane's ring
};

// What a family fixes: the attention Op and the largest round and materialization.
struct DFlash2Extents {
    BlockAttention attention     = BlockAttention::Single;
    std::int32_t rows            = 1; // blocks of a round
    std::int32_t columns         = 0; // columns of all of a round's blocks
    std::int32_t context_columns = 0; // columns of one materialization
    std::int32_t lanes           = 1; // sequences with rings
    std::uint32_t images         = 0; // state images of one lane's rings
    // Workspace the family's own steps hold beside a materialization and beside the candidates.
    std::size_t context_bytes = 0, head_bytes = 0;

    [[nodiscard]] std::int32_t proposals() const noexcept { return columns - 1; }
};

// One rank's operands: its geometry (shard_drafter), its weights, stream and device.
struct DFlash2CoreRank {
    const DFlash2Geometry* geometry = nullptr;
    const DFlash2Operands* operands = nullptr;
    Ranks::Rank rank;
};

// A family's ranks, each with the `target` Parameters its own steps read, once those in use have
// them: its constructor reads the targets before the core checks the rest of a rank.
template <class Rank>
[[nodiscard]] PerRank<Rank> with_targets(const PerRank<Rank>& ranks, int width) {
    for (int r = 0; r < (width == 2 ? 2 : 1); ++r) {
        if (ranks[at(r)].target == nullptr) {
            throw std::invalid_argument("DFlash2 drafter: incomplete rank " + std::to_string(r));
        }
    }
    return ranks;
}

// Context from `features` (BF16 [features x H, width rows], row b's columns from b width on): the
// first count[b] of a row (I32 [rows]), ending at frontier[b] (I32 [rows]), into the rings of the
// rows' `lanes` (I32 [rows]), or without them of one row into those of `lane`.
struct DFlash2Context {
    std::int32_t rows = 1, width = 0, lane = 0;
    PerRank<Tensor> features, frontier, count, lanes;
};

// The blocks of one round; begin_blocks fills in the views.
struct DFlash2Blocks {
    std::int32_t rows = 1, width = 0; // blocks, columns of each
    PerRank<Tensor> frontier, lanes;  // I32 [rows]: the anchors' positions, their lanes (ByLanes)
    PerRank<Tensor> residual;         // BF16 [H, width rows]
    PerRank<Tensor> positions;        // I32 [width rows]

    // Block b's anchor column on rank r.
    [[nodiscard]] Tensor anchor(int r, std::int32_t b) const {
        return residual[at(r)].slice(1, b * width, 1);
    }
};

// The walk over the offered candidates: the anchors and their positions (I32 [rows]), one sampling
// configuration per row, the destination of the drafts (I32 [rows proposals], row by row). A row's
// base position is its anchor's: draft i is drawn with the noise of the column that verifies it.
// `confidence` (no data: not asked for) is rank 0's destination of the drafts' confidence, two FP32
// per draft in the drafts' order (candidate_selector_path).
struct DFlash2Walk {
    std::int32_t rows = 1, proposals = 0;
    PerRank<Tensor> anchor, frontier, drafts;
    Tensor confidence;
    PerRank<const ops::SamplingConfig*> configs{};
    ops::CandidateDraw draw = ops::CandidateDraw::Categorical;
};

// Taps of an eagerly executing drafter (a test driver's dumps; never inside a captured round).
// capture() receives rank `rank`'s BF16 value with that rank's device current, read on `stream`:
// "context" and "context_normed" [H, width] of a materialization (after the feature projection,
// after the context norm); per layer `layer` "attention_conv_input" (the convolved normed input),
// "attention" (after the output projection), "attention_residual" (after the output-side
// convolution added), "mlp_conv_input", "mlp" (after the down projection) and "residual" (the
// layer's output), each [H, W]; then what the family taps itself. The replicated values come from
// rank 0 only; `layer` is -1 outside the layers.
class DraftTap {
public:
    virtual ~DraftTap()                       = default;
    virtual void capture(std::string_view stage, std::int32_t layer, int rank, const Tensor& value,
                         cudaStream_t stream) = 0;
};

class DFlash2Core {
public:
    // `geometry` is the drafter's, the ranks' are their shards. Every ring starts at zeros.
    // `embed(r, id, work, column)` writes the embedding of the token `id` (I32 [1]) into `column`
    // (BF16 [H, 1]) on rank r, with its device current: here the mask token's.
    template <class Embed>
    DFlash2Core(const DFlash2Geometry& geometry, PerRank<DFlash2CoreRank> ranks, int width,
                Collectives collectives, const DFlash2Extents& extents, Embed&& embed)
        : DFlash2Core(geometry, ranks, width, collectives, extents) {
        ranks_.each([&](int r) {
            Tensor column = state_[at(r)].masks.slice(1, 0, 1);
            embed(r, mask_token(r), ranks_.work(r), column);
            repeat_mask(r);
        });
    }

    // The ranks, for the family's own state and steps.
    [[nodiscard]] Ranks& ranks() noexcept { return ranks_; }

    [[nodiscard]] const Ranks& ranks() const noexcept { return ranks_; }

    [[nodiscard]] const DFlash2Operands& operands(int r) const { return *operands_[at(r)]; }

    // A workspace scope on every rank: what the family allocates for a materialization is released
    // with it.
    using Scopes = PerRank<std::optional<WorkspaceArena::Scope>>;
    void open(Scopes& scopes) const;

    void store_context(const DFlash2Context& context);
    // Eager: waits for the streams, empties the workspaces and returns `frontier` as each rank's
    // I32 [1], for a store_context outside a round.
    [[nodiscard]] PerRank<Tensor> eager_frontier(std::int32_t frontier);

    void begin_blocks(DFlash2Blocks& blocks);
    void run_layers(const DFlash2Blocks& blocks);
    // Rank r's states of the first `proposals` proposals of each block (BF16 [H, rows proposals]).
    [[nodiscard]] Tensor proposal_states(int r, const DFlash2Blocks& blocks,
                                         std::int32_t proposals);
    // Rank r's 16 best rows of each column of `logits` (BF16 [rank rows, columns]), whose first row
    // is the vocabulary's `first`.
    void offer_candidates(int r, const Tensor& logits, std::int32_t first);
    // Where a family whose head finds rank r's best rows itself writes them, in place of
    // offer_candidates: FP32 [2, 16, columns, ranks], vocab_top16_slots' pairs.
    [[nodiscard]] Tensor candidate_slots(int r, std::int32_t columns) const;
    void select(const DFlash2Walk& walk, const PerRank<Tensor>& states);

    // Every layer's ring of `lane` into or from state image `image`, on every rank; waits.
    void copy_image(std::int32_t lane, std::uint32_t image, bool save);

    // Test observation (ProgramExecution::observation): every layer's context ring of `lane`
    // on rank `r`, K and V each as dense BF16 bytes for the first `live_slots` ring slots. The
    // rank's device must be current.
    [[nodiscard]] std::vector<std::uint8_t> lane_ring_bytes(int r, std::int32_t lane,
                                                            std::int32_t live_slots) const;

    [[nodiscard]] std::uint32_t images() const noexcept { return extents_.images; }

    // The merged candidates of the last walk of `columns` proposals on rank r: ids I32 and unary
    // scores FP32, [16, columns], best first.
    [[nodiscard]] PerRank<Tensor> candidates(int r, std::int32_t columns) const;

    // Device bytes per rank of the state (with the images) and of the workspace, and of one state
    // image.
    [[nodiscard]] static std::size_t planned_bytes(const DFlash2Geometry& geometry,
                                                   const DFlash2Geometry& rank,
                                                   const DFlash2Extents& extents);
    [[nodiscard]] static std::size_t image_bytes(const DFlash2Geometry& rank);

    // The tap of the next eager calls (null: none), and rank r's value for it (replicated values:
    // rank 0's only, unless `every_rank`).
    void set_tap(DraftTap* tap) noexcept { tap_ = tap; }

    void tap(std::string_view stage, std::int32_t layer, int r, const Tensor& value,
             bool every_rank = false) const;

private:
    struct State {
        std::vector<ops::DraftKVCacheView> caches; // per layer, [D, Hkv, window, lanes]
        std::vector<std::vector<ops::DraftKVCacheView>> images; // per state image, one lane's
        Tensor masks;           // BF16 [H, proposals]: the mask token's embedding
        Tensor residual;        // BF16 [H, columns]
        Tensor positions;       // I32 [context_columns]
        Tensor block_positions; // I32 [columns]
        Tensor frontier;        // I32 [1]: where an eager materialization ends
        Tensor pairs;           // FP32 [2, 16, proposals, ranks]: the exchange
        Tensor ids, values;     // I32 / FP32 [16, proposals]: the merged candidates
        Tensor proposal_q;      // FP32 [16, proposals]: the selector's distribution
        // The selector's 16-byte aligned operands: I32 [rows], [rows], [proposals] and FP32
        // [2, proposals].
        Tensor anchor, base, drafts, confidence;
    };

    DFlash2Core(const DFlash2Geometry& geometry, PerRank<DFlash2CoreRank> ranks, int width,
                Collectives collectives, const DFlash2Extents& extents);
    [[nodiscard]] Tensor mask_token(int r);
    void repeat_mask(int r);

    DFlash2Geometry geometry_;
    DFlash2Extents extents_;
    Ranks ranks_;
    PerRank<const DFlash2Operands*> operands_;
    PerRank<std::int32_t> query_heads_{}, kv_heads_{};
    PerRank<State> state_;
    DraftTap* tap_ = nullptr;
};

} // namespace ninfer::models::drafters
