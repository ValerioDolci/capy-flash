#pragma once

// The per-sequence state of the Inkling 2 Text forward on one rank: everything a token leaves for
// the tokens after it, per visit slot (config.h Visit::slot, 48 for the released schedule).
//
//   local visits   K/V on a cyclic ring of window + kVisitStateMaxDrafts positions
//                  (CyclicKVCache, one layer per local slot, slot x mod capacity holds position x)
//   global visits  K/V of every position in page-major planes [D, 64, Hkv_r, pages] read through
//                  a PagedKVBatchLayerView (the BFloat16 storage profile: K BF16, V FP16) with an
//                  identity block table of one row
//   every visit    the four short-convolution tails, BF16 [C, 3] (column 0 = three tokens back):
//                  K and V over the rank's KV channels, post-attention and post-FFN over H
//
// The convolution tails and the batch-row index are the only state that must be zero at the
// start of a sequence (reset()); K/V rows are written before any call reads them.
//
// With `lanes` > 1 the state holds that many sequences: the rings have one lane each, the global
// planes hold `pages` pages per lane (lane l's row of the block table maps page p to l * pages +
// p) or, with a pool of `pool_pages`, the pool's pages, which a lane's table row maps as the
// caller assigns them (map_pages); the forward's batch row b reads the lane in rows()[b]. The
// convolution tails a call reads are those of its batch rows ("working rows", one block per row);
// each lane's tails are parked in a block of its own while another lane uses a working row (park,
// unpark: one copy of the block). At one lane the layout is the single sequence's, with no parked
// blocks. At tp 2 each rank holds its own VisitState: K/V and the K/V tails over its KV heads, the
// post-attention and post-FFN tails replicated (both ranks update them identically). The layout is
// planned into a caller-owned backing (LayoutBuilder), like the engine's other fixed state.

#include "core/cyclic_kv_cache.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "models/inkling2/config.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::models::inkling2 {

// Positions per page of the global visits' K/V planes.
inline constexpr std::int32_t kVisitStatePageTokens = 64;

// The most draft columns a speculative verification call carries after its anchor. A
// verification from frontier L writes positions up to L + kVisitStateMaxDrafts and may commit
// only L + 1; with rings of window + kVisitStateMaxDrafts positions, every slot such a rejected
// position overwrites held a position no query at or after the new frontier sees, so the rings
// need no rollback (the next call rewrites the rejected positions before reading them).
inline constexpr std::uint32_t kVisitStateMaxDrafts = 7;

struct VisitStateLayout {
    std::uint32_t max_context = 0; // positions a sequence may reach
    std::uint32_t lanes       = 1; // sequences held
    std::uint32_t pages       = 0; // per global visit and lane (a lane's table row)
    std::uint32_t pool_pages  = 0; // > 0: the planes' pages, shared by the lanes
    // Per slot: the local ring layer or the global plane index.
    std::vector<LayerKind> kinds;
    std::vector<std::uint32_t> index;
    CyclicKVCacheLayout ring;
    std::vector<TensorRegion> global_k, global_v; // per global visit
    TensorRegion table;                           // I32 [pages, lanes]
    // Per slot: key, value, attention, ffn tails of working row 0; then the I32 [lanes] batch
    // rows' lanes (= 0 at one lane). At one lane, one contiguous range [zero_begin, zero_end) that
    // reset() clears.
    std::vector<std::array<TensorRegion, 4>> tails;
    TensorRegion row;
    std::size_t zero_begin = 0;
    std::size_t zero_end   = 0;
    // Lanes > 1: working row r's tails are row 0's moved by r * row_stride; each lane's parked
    // block starts at parked[lane]; a block is row_bytes long.
    std::size_t row_stride = 0;
    std::size_t row_bytes  = 0;
    std::vector<std::size_t> parked;
    std::size_t bytes = 0;
};

// Plans the state of one rank for `lanes` sequences of up to `max_context` positions each, their
// global K/V in `pool_pages` shared pages when given (lanes > 1). `config` is the rank's geometry
// (execution/tp.h shard_text_config at tp 2).
[[nodiscard]] VisitStateLayout plan_visit_state(LayoutBuilder& builder, const TextConfig& config,
                                                std::uint32_t max_context, std::uint32_t lanes = 1,
                                                std::uint32_t pool_pages = 0);

class VisitState {
public:
    // The four convolution tails of one visit slot, BF16 ne = {C, 3}.
    struct ConvTails {
        Tensor key, value, attention, ffn;
    };

    // Binds `layout` to `backing` (at least layout.bytes, on the current device) and writes the
    // identity block table. Call reset() before the first token.
    VisitState(DeviceSpan backing, const VisitStateLayout& layout);
    ~VisitState();
    VisitState(const VisitState&)            = delete;
    VisitState& operator=(const VisitState&) = delete;

    [[nodiscard]] std::uint32_t max_context() const noexcept { return layout_.max_context; }

    [[nodiscard]] std::uint32_t lanes() const noexcept { return layout_.lanes; }

    // Starts a new sequence: zeroes every convolution tail (stream ordered on `stream`). At one
    // lane only.
    void reset(cudaStream_t stream) const;

    // Lanes > 1, stream ordered: zeroes working row `row`'s tails or lane `lane`'s parked tails;
    // copies working row `row`'s tails into lane `lane`'s parked block, or back.
    void reset_row(std::uint32_t row, cudaStream_t stream) const;
    void reset_parked(std::uint32_t lane, cudaStream_t stream) const;
    void park(std::uint32_t row, std::uint32_t lane, cudaStream_t stream) const;
    void unpark(std::uint32_t lane, std::uint32_t row, cudaStream_t stream) const;

    // With a pool: lane `lane`'s table row maps its pages 0.. to `pages` (pool page indices);
    // synchronous.
    void map_pages(std::uint32_t lane, std::span<const std::int32_t> pages) const;

    [[nodiscard]] bool global(std::uint32_t slot) const;
    // The tails of working row `row` (0: the only one at one lane).
    [[nodiscard]] ConvTails tails(std::uint32_t slot, std::uint32_t row = 0) const;
    // The tails of working rows 0..count-1 as one view each, ne = {C, 3, count} with the rows at
    // stride nb[2] (each row contiguous).
    [[nodiscard]] ConvTails row_tails(std::uint32_t slot, std::int32_t count) const;
    // The K/V of a local slot (ring) or of a global slot (pages); the other kind throws.
    [[nodiscard]] CyclicKVCacheLayerView ring(std::uint32_t slot) const;
    [[nodiscard]] PagedKVBatchLayerView pages(std::uint32_t slot) const;

    // Device I32 [1]: batch row 0's ring lane and block-table row ({0} at one lane).
    [[nodiscard]] const Tensor& row() const noexcept { return row_; }

    // Device I32 [count]: the lanes of batch rows 0..count-1 (the caller writes them).
    [[nodiscard]] Tensor rows(std::int32_t count) const;

private:
    VisitStateLayout layout_;
    DeviceSpan backing_;
    std::unique_ptr<CyclicKVCache> ring_;
    Tensor table_, row_, rows_;
};

} // namespace ninfer::models::inkling2
