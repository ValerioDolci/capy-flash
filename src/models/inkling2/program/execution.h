#pragma once

#include "models/prompt_end.h"
#include "models/vision/prefill_session.h"
#include "ninfer/types.h"
#include "runtime/contract/row_constraint.h"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer {
struct ExecutionContext;
}

namespace ninfer::models::lanes {
struct TpTransportStatus;
}

namespace ninfer::models::inkling2 {

using lanes::TpTransportStatus;

namespace execution {
class Parameters;
}

namespace detail {

struct SequenceLayout;

// With paired drafters: what one fed ordinary step and one round of each drafter (DSpark, DFlash2)
// took at startup at context `position`, from the captured graphs (median of a few after two).
struct StartupCosts {
    std::uint32_t position = 0;
    double step_ms         = 0.0;
    std::array<double, 2> round_ms{};
};

// The model execution the Program drives: per-lane visit state, the forward over prompt chunks and
// single decode tokens on every rank, and token selection from the rank-0 logits. Lanes are
// Program lanes; positions are absolute token positions of the lane's sequence.
class ProgramExecution {
public:
    virtual ~ProgramExecution() = default;

    // Clears lane `lane`'s visit state (KV, rings, convolution tails) for a new sequence. With a
    // drafter that follows no other lane's sequence, the drafter follows this one (drafts()).
    virtual void reset(std::uint32_t lane) = 0;
    // The lane's sequence ended: a drafter that followed it is free for the next reset(), and its
    // pool pages return to the pool.
    virtual void release(std::uint32_t lane) noexcept = 0;
    // With a pool (SequenceLayout::pool_pages): the pages no lane holds, and the mapping of pool
    // pages for positions [0, positions) of lane `lane` (after its reset; false: not enough).
    [[nodiscard]] virtual std::uint32_t pool_free_pages() const noexcept             = 0;
    [[nodiscard]] virtual bool map_lane(std::uint32_t lane, std::uint32_t positions) = 0;
    // Whether the drafter follows lane `lane`'s sequence: only then may speculate() run on it.
    // With paired drafters a multi-row step (decode_rows) keeps feeding them the lane's states, as
    // its ordinary step does; with one drafter the lane loses it for the rest of its sequence.
    [[nodiscard]] virtual bool drafts(std::uint32_t lane) const noexcept = 0;
    // One ordinary decode step of every row in one forward: row b runs tokens[b] at positions[b]
    // on lane lanes[b] (distinct lanes, each with its last committed token not yet executed) and
    // returns the token chosen from its logits with select[b] and the penalty history generated[b],
    // among those constraints[b] admits (null, or no constraints at all: every token).
    [[nodiscard]] virtual std::vector<TokenId>
    decode_rows(std::span<const std::uint32_t> lanes, std::span<const TokenId> tokens,
                std::span<const std::uint32_t> positions,
                std::span<const ResolvedSamplingParameters* const> select,
                std::span<const std::span<const TokenId>> generated,
                std::span<runtime::RowConstraint* const> constraints = {}) = 0;
    // The anchor image of lane `lane`: the state that a position-ordered resume cannot rebuild
    // from the global K/V (the local rings and the convolution tails), copied on every rank.
    // restore_image puts it back; the global K/V stay where they are, since positions at or after
    // the image's frontier are written before they are read.
    virtual void save_image(std::uint32_t lane)    = 0;
    virtual void restore_image(std::uint32_t lane) = 0;
    // Runs tokens [position, position + tokens.size()) of the lane through the forward. With
    // `select`, returns the token chosen from the logits of the last one, among those `constraint`
    // (optional) admits, and with `end` also leaves there what those logits are. With `vision`, the
    // tokens' Vision chunk (PrefillSession::prepare_chunk), the rows of its item among the tokens
    // take the item's merged embeddings.
    [[nodiscard]] virtual std::optional<TokenId>
    prefill(std::uint32_t lane, std::span<const TokenId> tokens, std::uint32_t position,
            const ResolvedSamplingParameters* select, const vision::Chunk* vision = nullptr,
            runtime::RowConstraint* constraint = nullptr, PromptEnd* end = nullptr) = 0;
    // The token prefill() returns, with `select` and `constraint`, after the prompt that left
    // `end`. No lane changes.
    [[nodiscard]] virtual TokenId choose(const PromptEnd& end,
                                         const ResolvedSamplingParameters& select,
                                         runtime::RowConstraint* constraint) = 0;
    // With the Vision tower (SequenceLayout::vision): the Vision prefill of a prompt of
    // `prompt_tokens` tokens whose items are `items` with their `payloads` (both kept by the
    // caller while the session lives) and whose prefill reads the items of `uses`. The tower
    // encodes each item on the encoding rank over that rank's workspace when the first chunk that
    // reads it runs; at tp 2 the other rank receives the merged embeddings.
    [[nodiscard]] virtual std::unique_ptr<vision::PrefillSession>
    start_vision(const std::vector<vision::Item>& items,
                 std::vector<std::shared_ptr<const vision::Payload>>& payloads,
                 std::size_t prompt_tokens, std::vector<vision::UseSpan> uses) = 0;
    // Runs the lane's committed tokens not yet executed (the last generated one, after forced
    // control tokens all of them) from `position` and returns the token chosen from the logits of
    // the last, among those `constraint` (optional) admits; `generated` are the lane's committed
    // output tokens (the penalties' counts).
    [[nodiscard]] virtual TokenId decode(std::uint32_t lane, std::span<const TokenId> tokens,
                                         std::uint32_t position,
                                         const ResolvedSamplingParameters& select,
                                         std::span<const TokenId> generated,
                                         runtime::RowConstraint* constraint = nullptr) = 0;
    // The drafts per speculative round, 0 without a drafter.
    [[nodiscard]] virtual std::uint32_t draft_tokens() const noexcept = 0;
    // Whether the execution holds both of the artifact's drafters (--spec auto): speculate() then
    // runs the round of the drafter it is given.
    [[nodiscard]] virtual bool paired_drafters() const noexcept = 0;
    // With paired drafters and CUDA Graphs, the startup's step and round times; otherwise none.
    [[nodiscard]] virtual std::optional<StartupCosts> startup_costs() const = 0;
    // One speculative round: `anchor` (the last committed token, not yet executed) at position
    // `frontier` and `extent` (0 .. draft_tokens()) of the drafter's proposals verified in one
    // call; returns the licensed tokens (accepted proposals, then the correction or bonus), all
    // executed except the last, which is the next anchor. The drafter's context follows. A greedy
    // `select` accepts on the device (the argmax prefix) unless `constraint` (optional) refuses
    // one of its tokens; otherwise every column j in turn takes
    // the token the decode step's Host sampler draws at position frontier + j, with `generated`
    // and the tokens taken before it as the penalties' history, and the round stops at the first
    // token that is not the column's proposal: each token is the one an ordinary decode step
    // draws there (the same logits, history and draw). With paired drafters, `drafter` (Mtp or
    // DFlash2) proposes and the other's context follows; otherwise it is not read.
    [[nodiscard]] virtual std::vector<TokenId>
    speculate(std::uint32_t lane, TokenId anchor, std::uint32_t frontier, std::uint32_t extent,
              const ResolvedSamplingParameters& select, std::span<const TokenId> generated,
              SpeculativeBackend drafter, runtime::RowConstraint* constraint = nullptr) = 0;
    // After speculate(), when only the first `committed` licensed tokens are kept: the state
    // holds frontier + committed positions instead.
    virtual void settle(std::uint32_t lane, std::uint32_t committed) = 0;
    // log p(tokens[i] | tokens[0..i)) for i in [first_target, tokens.size()), on lane 0.
    [[nodiscard]] virtual std::vector<float> score(std::span<const TokenId> tokens,
                                                   std::uint32_t first_target) = 0;
    [[nodiscard]] virtual MemorySummary memory_summary() const                 = 0;
    virtual void reset_memory_peaks() noexcept                                 = 0;
    // The tp 2 all-reduces' transport (captured decode and eager calls); empty at tp 1.
    [[nodiscard]] virtual TpTransportStatus tp_transport() const = 0;
    // Lane `lane`'s visit state on every rank followed by the FP32 soft-capped logits of the last
    // column of the last call that wrote them, as bytes: two executions of the same calls compare
    // byte for byte (tests/models/inkling2/test_decode_graph.cpp).
    [[nodiscard]] virtual std::vector<std::uint8_t> snapshot(std::uint32_t lane) const = 0;
};

// The execution of `layout` over `parameters` (rank 0) and `peer_parameters` (rank 1 at tp 2,
// otherwise null). It warms every kernel up and, with CUDA Graphs, captures the decode step
// before it returns.
[[nodiscard]] std::unique_ptr<ProgramExecution>
make_program_execution(const execution::Parameters& parameters,
                       const execution::Parameters* peer_parameters, const SequenceLayout& layout,
                       ExecutionContext& execution);

// Per-rank startup layout of `max_context` and `max_concurrency` lanes over `parameters` (rank 0)
// and `peer_parameters` (rank 1 at tp 2, otherwise null).
[[nodiscard]] SequenceLayout plan_sequence_layout(const execution::Parameters& parameters,
                                                  const execution::Parameters* peer_parameters,
                                                  const EngineOptions& options);

} // namespace detail
} // namespace ninfer::models::inkling2
