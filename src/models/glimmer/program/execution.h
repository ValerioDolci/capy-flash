#pragma once

#include "models/glimmer/program/speculative/width.h"
#include "models/prompt_end.h"
#include "models/vision/prefill_plan.h"
#include "models/vision/prefill_session.h"
#include "models/vision/prompt_media.h"
#include "ninfer/types.h"
#include "runtime/contract/row_constraint.h"

#include <array>
#include <cstddef>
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

namespace ninfer::models::glimmer {

using lanes::TpTransportStatus;

namespace execution {
class Parameters;
}

namespace detail {

struct SequenceLayout;

// With --spec auto, the startup's timing of the decode steps of `rows` rows at one position: the
// median of a few fed ordinary steps and of a few rounds of that many rows, in milliseconds.
struct StartupCost {
    std::uint32_t rows     = 1;
    std::uint32_t position = 0;
    double step_ms         = 0.0;
    double round_ms        = 0.0;
};

// One row of a speculative round: `anchor` (the last committed token of the lane's sequence, not
// yet executed) at position `frontier`, `extent` of the round's drafts to verify, and how the row's
// tokens are chosen: `select` with the penalty history `generated`, among the tokens `constraint`
// (optional) admits. With --adaptive-draft N the extent of a round of one row reaches N; the round
// drafts N tokens when it is above the K of --draft-tokens, else K, verifies as many of the extent
// as pay at `price` and writes the count to `verified` (optional).
struct RoundRow {
    std::uint32_t lane                       = 0;
    TokenId anchor                           = 0;
    std::uint32_t frontier                   = 0;
    std::uint32_t extent                     = 0;
    const ResolvedSamplingParameters* select = nullptr;
    std::span<const TokenId> generated;
    runtime::RowConstraint* constraint = nullptr;
    speculative::WidthPrice price;
    std::uint32_t* verified = nullptr;
};

// Narrow test observation of the execution's state (program_transport_driver.cpp): every rank's
// KV bytes and capped FP32 logits, plus the drafter's live context rings and pending features with
// the frontiers that produced them. Empty members mean the corresponding observation is absent.
struct ProgramObservation {
    std::vector<std::uint8_t> kv;
    std::vector<std::uint8_t> logits;
    std::array<std::uint64_t, 2> kv_rank_bytes{};
    std::array<std::uint64_t, 2> logits_rank_bytes{};
    std::vector<std::uint8_t> drafter;
    std::uint32_t drafter_fed               = 0;
    std::uint32_t drafter_material_frontier = 0;
    std::uint32_t drafter_pending_columns   = 0;
};

// The model execution the Program drives: per-lane KV state, the forward over prompt chunks and
// single decode tokens on every rank, and token selection from the rank-0 logits. Lanes are
// Program lanes; positions are absolute token positions of the lane's sequence.
class ProgramExecution {
public:
    virtual ~ProgramExecution() = default;

    // Starts lane `lane`'s sequence, from the root (reset), from the state the lane's last sequence
    // left in it (resume) or from a state image (restore_image). The drafter goes on with the
    // context that state has of it: all of it after reset(), the lane's after resume(), the image's
    // after restore_image().
    virtual void reset(std::uint32_t lane)  = 0;
    virtual void resume(std::uint32_t lane) = 0;
    // The lane's sequence ended: its rings and its drafter's context stay until another sequence
    // takes the lane; the pool pages the lane still holds return to the pool.
    virtual void release(std::uint32_t lane) noexcept = 0;
    // With a pool (SequenceLayout::pool_pages): the free pages, held by no lane and by no caller of
    // detach_pages() or share_pages(); map_lane makes lane `lane` hold exactly the pages of
    // positions [0, positions), keeping those it already holds with their K/V (false: not enough
    // free pages, and nothing changes).
    [[nodiscard]] virtual std::uint32_t pool_free_pages() const noexcept             = 0;
    [[nodiscard]] virtual bool map_lane(std::uint32_t lane, std::uint32_t positions) = 0;
    // The pages of positions [0, positions) of the lane, in position order, now the caller's with
    // their K/V: a sequence that stops running keeps them. The lane's other pages return to the
    // pool. attach_pages gives them to a lane that holds none; free_pages gives them up.
    [[nodiscard]] virtual std::vector<std::int32_t>
    detach_pages(std::uint32_t lane, std::uint32_t positions) noexcept               = 0;
    virtual void attach_pages(std::uint32_t lane, std::vector<std::int32_t>&& pages) = 0;
    virtual void free_pages(std::vector<std::int32_t>&& pages) noexcept              = 0;
    // The lane's first `pages` pages, from here on the caller's as well; attach_shared gives a
    // caller's pages to a lane that holds none, and they stay the caller's too. A page returns to
    // the pool when its last user, lane or caller, gives it up. While it has several nobody writes
    // it: a call of a lane that would write one throws.
    [[nodiscard]] virtual std::vector<std::int32_t> share_pages(std::uint32_t lane,
                                                                std::uint32_t pages)    = 0;
    virtual void attach_shared(std::uint32_t lane, std::span<const std::int32_t> pages) = 0;
    // Whether the drafter holds the context a round of lane `lane` at `frontier` (its executed
    // tokens) reads: it was fed every position of its window before `frontier`. Otherwise the
    // lane's drafts are worth nothing (the round is still right).
    [[nodiscard]] virtual bool drafts(std::uint32_t lane,
                                      std::uint32_t frontier) const noexcept = 0;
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
    // State image `image` (below SequenceLayout::image_slots) of lane `lane` after its last call:
    // what a position-ordered resume cannot rebuild from the global K/V (the lane's local rings
    // and its drafter's context), copied on every rank. The drafter first consumes the lane's
    // features still pending, as it would before the lane's next call. restore_image
    // puts it back into any lane; the global K/V stay in their pages, since positions at or after
    // the image's frontier are written before they are read.
    virtual void save_image(std::uint32_t lane, std::uint32_t image)    = 0;
    virtual void restore_image(std::uint32_t lane, std::uint32_t image) = 0;
    // With SequenceLayout::shared_prefix_tokens an image also has room for one page of global K/V:
    // the lane's page `page` (counted in position order) copied into it, and from it into a page
    // that only the lane uses.
    virtual void save_page(std::uint32_t lane, std::uint32_t page, std::uint32_t image)    = 0;
    virtual void restore_page(std::uint32_t lane, std::uint32_t page, std::uint32_t image) = 0;
    // Runs tokens [position, position + tokens.size()) of the lane through the forward. With
    // `select`, returns the token chosen from the logits of the last one, among those `constraint`
    // (optional) admits, and with `end` also leaves there what those logits are. With `vision`, the
    // tokens' Vision chunk (PrefillSession::prepare_chunk), the rows of its image among the tokens
    // take the image's merged embeddings. `drafted_at` is the next frontier, at or after these
    // tokens' end, where the lane may be drafted or an image of it taken: the drafter is fed only
    // the window of positions it reads there (0: every token). `route_tokens` as
    // exec::ForwardColumns.
    [[nodiscard]] virtual std::optional<TokenId>
    prefill(std::uint32_t lane, std::span<const TokenId> tokens, std::uint32_t position,
            const ResolvedSamplingParameters* select, const vision::Chunk* vision = nullptr,
            runtime::RowConstraint* constraint = nullptr, PromptEnd* end = nullptr,
            std::uint32_t drafted_at = 0, std::uint32_t route_tokens = 0) = 0;
    // The token prefill() returns, with `select` and `constraint`, after the prompt that left
    // `end`. No lane changes.
    [[nodiscard]] virtual TokenId choose(const PromptEnd& end,
                                         const ResolvedSamplingParameters& select,
                                         runtime::RowConstraint* constraint) = 0;
    // With the image tower (SequenceLayout::vision): the Vision prefill of a prompt of
    // `prompt_tokens` tokens whose images are `items` with their `payloads` (both kept by the
    // caller while the session lives) and whose prefill reads the images of `uses`. The tower
    // encodes each image on the encoding rank over that rank's workspace when the first chunk that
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
    // The drafts per speculative round (--draft-tokens), 0 without a drafter.
    [[nodiscard]] virtual std::uint32_t draft_tokens() const noexcept = 0;
    // With --spec auto and CUDA Graphs: the startup's timings for every number of rows a round may
    // have, at the cost table's contexts that fit the capacity (and the pool, a sequence per row)
    // and at the largest round that fits (else none).
    [[nodiscard]] virtual std::vector<StartupCost> startup_costs() const = 0;
    // One speculative round of every row in one call (distinct lanes, at most
    // speculative::kMaxRows): each row's first `extent` (0 ..
    // speculative::round_drafts(draft_tokens(), rows), or one row's with --adaptive-draft:
    // RoundRow) proposals of the drafter are verified, and the round writes the drafts + 1
    // positions of every row. Returns each row's licensed tokens (accepted proposals, then the
    // correction or bonus), all executed except the last, which is the row's next anchor. The
    // drafter's context follows. Each token is the one an ordinary decode step draws there (the
    // same logits, history and draw).
    [[nodiscard]] virtual std::vector<std::vector<TokenId>>
    speculate(std::span<const RoundRow> rows) = 0;
    // After speculate(), when only the first `committed` tokens licensed to the lane are kept: its
    // state holds frontier + committed positions instead.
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

    // Narrow test observation: every rank's KV bytes and capped logits, and with a drafter its
    // live context rings followed by pending feature columns, with frontiers and byte counts.
    [[nodiscard]] virtual ProgramObservation observation(std::uint32_t lane) const {
        (void)lane;
        return {};
    }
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
