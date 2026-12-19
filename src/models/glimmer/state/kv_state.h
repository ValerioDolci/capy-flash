#pragma once

// The per-sequence state of the Glimmer Text forward on one rank: the K/V every token leaves for
// the tokens after it, per layer.
//
//   local layers   K/V BF16 on a cyclic ring of window + kKvStateMaxDrafts positions (RingKv, one
//                  ring layer per local layer, slot x mod capacity holds position x)
//   global layers  K/V BF16 of every position in page-major planes [D, 64, Hkv_r, pages] read
//                  through a block table; at one lane the table is the identity
//
// No other state is recurrent: every K/V row is written before a call reads it, and reset()
// clears only the batch row.
//
// With `lanes` > 1 the state holds that many sequences: the rings have one lane each, the global
// planes hold `pages` pages per lane (lane l's row of the block table maps page p to l * pages +
// p) or, with a pool of `pool_pages`, the pool's pages, which a lane's table row maps as the
// caller assigns them (map_pages); the forward's batch row b reads the lane in rows()[b] for its
// ring lane and its table row. At tp 2 each rank holds its own KvState over its KV heads. The
// layout is planned into a caller-owned backing (LayoutBuilder), like the engine's other fixed
// state, the rings first: they are one contiguous range (an anchor image).

#include "core/layout.h"
#include "core/tensor.h"
#include "models/glimmer/config.h"
#include "models/glimmer/state/ring_kv.h"
#include "ninfer/ops/glimmer_attention.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::models::glimmer {

// Positions per page of the global layers' K/V planes.
inline constexpr std::int32_t kKvStatePageTokens = 64;

// The most draft columns a speculative verification call carries after its anchor. A
// verification from frontier L writes positions up to L + kKvStateMaxDrafts and may commit only
// L + 1; with rings of window + kKvStateMaxDrafts positions, every slot such a rejected position
// overwrites held a position no query at or after the new frontier sees, so the rings need no
// rollback (the next call rewrites the rejected positions before reading them). The global pages
// are rewritten from the frontier.
inline constexpr std::uint32_t kKvStateMaxDrafts = 15;

// The ring capacity of a window: window + kKvStateMaxDrafts positions.
[[nodiscard]] constexpr std::uint32_t ring_capacity(std::uint32_t window) noexcept {
    return window + kKvStateMaxDrafts;
}

struct KvStateLayout {
    std::uint32_t max_context = 0; // positions a sequence may reach
    std::uint32_t lanes       = 1; // sequences held
    std::uint32_t pages       = 0; // per global layer and lane (a lane's table row)
    std::uint32_t pool_pages  = 0; // > 0: the planes' pages, shared by the lanes
    // Per layer: the ring layer or the global plane index.
    std::vector<LayerKind> kinds;
    std::vector<std::uint32_t> index;
    RingKvLayout ring;
    std::vector<TensorRegion> global_k, global_v; // per global layer
    TensorRegion table;                           // I32 [pages, lanes]
    TensorRegion row;                             // I32 [lanes]: the batch rows' lanes
    TensorRegion arrivals; // I32: the attention Ops' coordination words, zero between calls
    // The rings' one contiguous byte range (empty without local layers).
    std::size_t ring_begin = 0;
    std::size_t ring_end   = 0;
    std::size_t bytes      = 0;
};

// Plans the state of one rank for `lanes` sequences of up to `max_context` positions each, their
// global K/V in `pool_pages` shared pages when given (lanes > 1). `config` is the rank's geometry
// (execution/tp.h shard_text_config at tp 2).
[[nodiscard]] KvStateLayout plan_kv_state(LayoutBuilder& builder, const TextConfig& config,
                                          std::uint32_t max_context, std::uint32_t lanes = 1,
                                          std::uint32_t pool_pages = 0);

class KvState {
public:
    // Binds `layout` to `backing` (at least layout.bytes, on the current device) and writes the
    // block table (synchronous). At one lane, call reset() before the first token.
    KvState(DeviceSpan backing, const KvStateLayout& layout);
    ~KvState();
    KvState(const KvState&)            = delete;
    KvState& operator=(const KvState&) = delete;

    [[nodiscard]] const KvStateLayout& layout() const noexcept { return layout_; }

    [[nodiscard]] std::uint32_t max_context() const noexcept { return layout_.max_context; }

    [[nodiscard]] std::uint32_t lanes() const noexcept { return layout_.lanes; }

    // Starts a new sequence: zeroes the batch row's lane (stream ordered on `stream`). At one lane
    // only; with more, the caller writes the rows' lanes before every call.
    void reset(cudaStream_t stream) const;

    // With a pool: lane `lane`'s table row maps its pages 0.. to `pages` (pool page indices);
    // synchronous.
    void map_pages(std::uint32_t lane, std::span<const std::int32_t> pages) const;

    [[nodiscard]] bool global(std::uint32_t layer) const;
    // The K/V of a local layer (ring) or of a global layer (pages); the other kind throws.
    [[nodiscard]] ops::GlimmerRingView ring(std::uint32_t layer) const;
    [[nodiscard]] ops::GlimmerPagedView pages(std::uint32_t layer) const;

    // Device I32 [1]: batch row 0's ring lane and block-table row ({0} at one lane).
    [[nodiscard]] const Tensor& row() const noexcept { return row_; }

    // Device I32 [count]: the lanes of batch rows 0..count-1 (the caller writes them).
    [[nodiscard]] Tensor rows(std::int32_t count) const;

private:
    KvStateLayout layout_;
    DeviceSpan backing_;
    std::unique_ptr<RingKv> ring_;
    Tensor table_, row_, rows_, arrivals_;
};

} // namespace ninfer::models::glimmer
