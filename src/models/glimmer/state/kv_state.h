#pragma once

// The per-sequence state of the Glimmer Text forward on one rank: the K/V every token leaves for
// the tokens after it, per layer.
//
//   local layers   K/V BF16 on a cyclic ring of window + kKvStateMaxDrafts positions (RingKv, one
//                  ring layer per local layer, slot x mod capacity holds position x)
//   global layers  K/V of every position in page-major planes [D, 64, Hkv_r, pages] read through a
//                  block table, BF16 or K8V4 (K in INT8, V in NVFP4, codes and scales of each,
//                  ops::GlimmerK8v4PagedView); at one lane without a pool the table is the
//                  identity
//
// No other state is recurrent: every K/V row is written before a call reads it, and reset()
// clears only the batch row.
//
// With `lanes` > 1 the state holds that many sequences: the rings have one lane each and the global
// planes hold `pages` pages per lane (lane l's row of the block table maps page p to l * pages +
// p); the forward's batch row b reads the lane in rows()[b] for its ring lane and its table row.
// With a pool of `pool_pages` (any number of lanes) the planes hold the pool's pages instead, which
// a lane's table row maps as the caller assigns them (map_pages), so pages no lane maps can keep
// the global K/V of sequences that do not run. At tp 2 each rank holds its own KvState over its KV
// heads. The layout is planned into a caller-owned backing (LayoutBuilder), like the engine's other
// fixed state. A state image is a copy of one lane's rings (lane_rings).

#include "core/layout.h"
#include "core/tensor.h"
#include "models/glimmer/config.h"
#include "models/glimmer/state/ring_kv.h"
#include "ninfer/ops/glimmer_attention.h"
#include "ninfer/ops/glimmer_attention_k8v4.h"
#include "ninfer/types.h"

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
    std::uint32_t pool_pages  = 0; // > 0: the planes' pages, mapped by the caller (map_pages)
    KvCacheStorage storage    = KvCacheStorage::BFloat16; // of the global layers
    // Per layer: the ring layer or the global plane index.
    std::vector<LayerKind> kinds;
    std::vector<std::uint32_t> index;
    RingKvLayout ring;
    // Per global layer; with K8V4 the codes, their scales in the vectors below.
    std::vector<TensorRegion> global_k, global_v;
    std::vector<TensorRegion> global_k_scales, global_v_scales;
    TensorRegion table;    // I32 [pages, lanes]
    TensorRegion row;      // I32 [lanes]: the batch rows' lanes
    TensorRegion arrivals; // I32: the attention Ops' coordination words, zero between calls
    std::size_t bytes = 0;
};

struct ByteRange {
    std::size_t offset = 0;
    std::size_t bytes  = 0;
};

// The backing's bytes that hold lane `lane`'s rings, in layout order: one range at one lane, one
// per ring plane at more, whose last axis is the lane. Every lane's are the same bytes long.
[[nodiscard]] std::vector<ByteRange> lane_rings(const KvStateLayout& layout, std::uint32_t lane);

// The backing's bytes that hold page `page` of the global planes, one range per plane in layout
// order. Every page's are the same bytes long.
[[nodiscard]] std::vector<ByteRange> page_ranges(const KvStateLayout& layout, std::uint32_t page);

// --kv-dtype k8v4: keys of 8 bits, here INT8 with an FP16 scale per 64 values, and NVFP4 values.
inline constexpr KvCacheStorage kKvStateK8v4 = KvCacheStorage::Fp8KeyNvfp4Value;

// Whether the global layers can keep their K/V in `storage`.
[[nodiscard]] constexpr bool kv_state_stores(KvCacheStorage storage) noexcept {
    return storage == KvCacheStorage::BFloat16 || storage == kKvStateK8v4;
}

// The bytes of one page of every global layer on a rank with geometry `config`.
[[nodiscard]] std::size_t global_page_bytes(const TextConfig& config, KvCacheStorage storage);

// Plans the state of one rank for `lanes` sequences of up to `max_context` positions each, their
// global K/V in `storage`, in a pool of `pool_pages` pages when given. `config` is the rank's
// geometry (execution/tp.h shard_text_config at tp 2).
[[nodiscard]] KvStateLayout plan_kv_state(LayoutBuilder& builder, const TextConfig& config,
                                          std::uint32_t max_context, std::uint32_t lanes = 1,
                                          std::uint32_t pool_pages = 0,
                                          KvCacheStorage storage   = KvCacheStorage::BFloat16);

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

    // With a pool: lane `lane`'s table row maps its pages first.. to `pages` (pool page indices);
    // synchronous.
    void map_pages(std::uint32_t lane, std::uint32_t first,
                   std::span<const std::int32_t> pages) const;

    [[nodiscard]] bool global(std::uint32_t layer) const;
    // The K/V of a local layer (ring) or of a global layer (its pages in BF16 or in K8V4); another
    // kind or storage throws.
    [[nodiscard]] ops::GlimmerRingView ring(std::uint32_t layer) const;
    [[nodiscard]] ops::GlimmerPagedView pages(std::uint32_t layer) const;
    [[nodiscard]] ops::GlimmerK8v4PagedView k8v4_pages(std::uint32_t layer) const;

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
