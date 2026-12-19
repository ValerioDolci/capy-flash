#pragma once

#include "ninfer/types.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer {
struct ExecutionContext;
}

namespace ninfer::models::glimmer {

struct TpTransportStatus;

namespace execution {
class Parameters;
}

namespace detail {

struct SequenceLayout;

// With --spec auto, the startup's timing of the decode steps at one position: the median of a few
// fed ordinary steps and of a few rounds of the layout's K, in milliseconds.
struct StartupCost {
    std::uint32_t position = 0;
    double step_ms         = 0.0;
    double round_ms        = 0.0;
};

// The model execution the Program drives: per-lane KV state, the forward over prompt chunks and
// single decode tokens on every rank, and token selection from the rank-0 logits. Lanes are
// Program lanes; positions are absolute token positions of the lane's sequence.
class ProgramExecution {
public:
    virtual ~ProgramExecution() = default;

    // Starts lane `lane`'s sequence. With a drafter that follows no other lane's sequence, the
    // drafter follows this one (drafts()).
    virtual void reset(std::uint32_t lane) = 0;
    // The lane's sequence ended: a drafter that followed it is free for the next reset(), and its
    // pool pages return to the pool.
    virtual void release(std::uint32_t lane) noexcept = 0;
    // With a pool (SequenceLayout::pool_pages): the pages no lane holds, and the mapping of pool
    // pages for positions [0, positions) of lane `lane` (after its reset; false: not enough).
    [[nodiscard]] virtual std::uint32_t pool_free_pages() const noexcept             = 0;
    [[nodiscard]] virtual bool map_lane(std::uint32_t lane, std::uint32_t positions) = 0;
    // Whether the drafter follows lane `lane`'s sequence: only then may speculate() run on it.
    [[nodiscard]] virtual bool drafts(std::uint32_t lane) const noexcept = 0;
    // One ordinary decode step of every row in one forward: row b runs tokens[b] at positions[b]
    // on lane lanes[b] (distinct lanes, each with its last committed token not yet executed) and
    // returns the token chosen from its logits with select[b] and the penalty history generated[b].
    [[nodiscard]] virtual std::vector<TokenId>
    decode_rows(std::span<const std::uint32_t> lanes, std::span<const TokenId> tokens,
                std::span<const std::uint32_t> positions,
                std::span<const ResolvedSamplingParameters* const> select,
                std::span<const std::span<const TokenId>> generated) = 0;
    // The anchor image of lane `lane`: the state that a position-ordered resume cannot rebuild
    // from the global K/V (the local rings), copied on every rank. restore_image puts it back; the
    // global K/V stay where they are, since positions at or after the image's frontier are written
    // before they are read.
    virtual void save_image(std::uint32_t lane)    = 0;
    virtual void restore_image(std::uint32_t lane) = 0;
    // Runs tokens [position, position + tokens.size()) of the lane through the forward. With
    // `select`, returns the token chosen from the logits of the last one.
    [[nodiscard]] virtual std::optional<TokenId>
    prefill(std::uint32_t lane, std::span<const TokenId> tokens, std::uint32_t position,
            const ResolvedSamplingParameters* select) = 0;
    // Runs the lane's committed tokens not yet executed (the last generated one, after forced
    // control tokens all of them) from `position` and returns the token chosen from the logits of
    // the last; `generated` are the lane's committed output tokens (the penalties' counts).
    [[nodiscard]] virtual TokenId decode(std::uint32_t lane, std::span<const TokenId> tokens,
                                         std::uint32_t position,
                                         const ResolvedSamplingParameters& select,
                                         std::span<const TokenId> generated) = 0;
    // The drafts per speculative round, 0 without a drafter.
    [[nodiscard]] virtual std::uint32_t draft_tokens() const noexcept = 0;
    // With --spec auto at one lane and CUDA Graphs: the startup's timings at the cost table's
    // contexts that fit the capacity and at the largest round the capacity holds (else none).
    [[nodiscard]] virtual std::vector<StartupCost> startup_costs() const = 0;
    // One speculative round: `anchor` (the last committed token, not yet executed) at position
    // `frontier` and `extent` (0 .. draft_tokens()) of the drafter's proposals verified in one
    // call; returns the licensed tokens (accepted proposals, then the correction or bonus), all
    // executed except the last, which is the next anchor. The drafter's context follows. Each
    // token is the one an ordinary decode step draws there (the same logits, history and draw).
    [[nodiscard]] virtual std::vector<TokenId>
    speculate(std::uint32_t lane, TokenId anchor, std::uint32_t frontier, std::uint32_t extent,
              const ResolvedSamplingParameters& select, std::span<const TokenId> generated) = 0;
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
    // Lane `lane`'s KV state on every rank followed by the capped FP32 logits of the last column
    // of the last call that wrote them, as bytes: two executions of the same calls compare byte
    // for byte (tests/models/glimmer/test_decode_graph.cpp).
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
} // namespace ninfer::models::glimmer
