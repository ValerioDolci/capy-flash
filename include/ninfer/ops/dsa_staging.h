#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/dsa.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

// ---------------------------------------------------------------------------------------------
// DSA K/V staging (active KV in RAM, docs/maintainer/active-kv-in-ram.md)
//
// The K/V planes of a DSA layer (codes and scales; DsaKvLayerView) may live in pinned,
// device-mapped Host memory. A staging region is device memory laid out as the same K/V planes
// (same profile, page-major [X, 64, 1, pages]) behind an identity block table: the Ops below copy
// the K/V rows a dsa_attention call will read into it and give dsa_attention a selection over the
// region, so dsa_attention reads exactly the bytes, in exactly the selection order, it would read
// from the source pages and its output is bit-identical. The indexer planes are not staged
// (dsa_select reads them where they are).
//
// The region is addressed in 4-token blocks: region slot s occupies rows (s % 16) * 4 .. +3 of
// region page s / 16. Cache position p of a source row belongs to block p / 4.

/** Per-layer counters a staging call adds to when the caller asks for them (`stats`). */
enum DsaStagingStat : std::int32_t {
    kDsaStagingHits = 0,    // cacheable block whose slot already held it
    kDsaStagingMisses,      // cacheable block copied into its slot
    kDsaStagingShared,      // block another column of the same call had claimed
    kDsaStagingUncacheable, // block not wholly before the window, copied into the overflow
    kDsaStagingCollisions,  // every way of the set claimed by other blocks of the call: overflow
    kDsaStagingPages,       // pages copied by dsa_stage_visible_pages
    kDsaStagingBlockCalls,  // dsa_stage_selected_blocks calls
    kDsaStagingPageCalls,   // dsa_stage_visible_pages calls
    kDsaStagingUnionCalls,  // dsa_stage_selected_union calls
    kDsaStagingUnionStaged, // blocks copied by dsa_stage_selected_union
    kDsaStagingStatCount
};

/** Words of DsaStagingRegion::counters per layer. */
inline constexpr std::int32_t kDsaStagingCounterWords = 8;

/**
 * Persistent staging state of one device for `layers` DSA layers of one profile and the
 * `table_rows` KV table rows a call may name (one per concurrent request). Layer l's cache slots
 * are [l * cache_blocks, (l + 1) * cache_blocks), shared by every table row; the overflow slots
 * follow all layers. The caller owns the memory and initializes it: tags -1, claims 0, counters 0
 * except word 0 (epoch) = 1, row_starts 0, stats 0, pages.block_tables[i] = i, table_row = 0.
 */
struct DsaStagingRegion {
    // K/V planes [X, 64, 1, total_pages] of the profile (index planes empty) and the identity
    // block table I32 [total_pages, 1].
    DsaKvLayerView pages;
    Tensor table_row; // I32 [table_rows] = 0: the identity row, one entry per lane of a call
    // I64 [layers * cache_blocks]: (generation << 32 | key) of the block a slot holds, key =
    // table row << 20 | block index (table rows below 4096, blocks below 2^20); -1 = empty.
    Tensor tags;
    Tensor claims;   // I64 [layers * cache_blocks]: (epoch << 32 | key) of a call's claimant
    Tensor counters; // I32 [layers * kDsaStagingCounterWords]: epoch, finished CTAs, overflow
                     // cursor, spare, generation, 3 spare words
    // I32 [layers * table_rows]: 1 + the first position of each table row's last decode/verify
    // call of the layer (0: none yet).
    Tensor row_starts;
    Tensor stats; // I64 [layers * kDsaStagingStatCount]
    std::int32_t layers          = 0;
    std::int32_t table_rows      = 1;
    std::int32_t cache_blocks    = 0; // per layer, a multiple of 16
    std::int32_t overflow_blocks = 0; // a multiple of 16

    [[nodiscard]] std::int32_t total_pages() const noexcept {
        return (layers * cache_blocks + overflow_blocks) / 16;
    }
};

/** 4-token blocks a staging region holds (every layer's cache slots and the overflow). */
[[nodiscard]] inline std::int64_t dsa_staging_region_blocks(const DsaStagingRegion& region) {
    return static_cast<std::int64_t>(region.layers) * region.cache_blocks + region.overflow_blocks;
}

/**
 * Copies whole pages for a prefill call of W columns of one lane (cache_positions I32 [W,1],
 * valid_columns empty or I32 [1], table_rows I32 [1]): with n = 1 + the largest cache position of
 * the valid columns, logical page i < ceil(n / 64) of the lane's row of kv.block_tables is copied,
 * every K/V code and scale plane, from `kv` to region page i; then
 * dsa_attention(q, selected, counts, region.table_row[0, 1), region.pages, ...) equals
 * dsa_attention(q, selected, counts, table_rows, kv, ...) bit for bit for any selection of
 * positions below n. Region pages from ceil(n / 64) on are not written. State: every tag of every
 * layer becomes -1 (the copied pages overwrite cache slots). `max_visible_keys` is the host launch
 * envelope (>= n, ceil(max_visible_keys / 64) <= region.total_pages()). With `stats`, the call
 * adds to layer 0's counters (it has no layer).
 */
void dsa_stage_visible_pages(const DsaKvLayerView& kv, const Tensor& cache_positions,
                             const Tensor& valid_columns, const Tensor& table_rows,
                             std::uint32_t max_visible_keys, const DsaStagingRegion& region,
                             bool stats, cudaStream_t stream);

/**
 * Prefill when the region cannot hold one layer of the visible context, or when the call selects
 * few of its blocks: copies the 4-token blocks the selections of a call of W columns of one lane
 * name (selected I32 [max_selected, W, 1] and counts I32 [W, 1] as dsa_select writes them,
 * table_rows I32 [1]) into region slots 0, 1, ... in ascending block order, and rewrites the
 * selection onto them: for every column w and entry j < counts[w],
 * rewritten[j, w] = slot * 4 + (selected[j, w] & 3), where the region rows of `slot` hold, when
 * the call completes, the K/V rows of block selected[j, w] / 4 of the lane's table row. Entries
 * past a count are not written. Then dsa_attention(q, rewritten, counts, region.table_row[0, 1),
 * region.pages, ...) equals dsa_attention(q, selected, counts, table_rows, kv, ...) bit for bit
 * (with the same split_columns). The distinct blocks must fit dsa_staging_region_blocks(region),
 * which W * max_selected <= it guarantees (a larger union, or a block at or beyond
 * ceil(max_visible_keys / 4), traps). `max_visible_keys` is the host launch envelope (>= every
 * cache position + 1). State: every tag of every layer becomes -1. `workspace` holds
 * dsa_stage_selected_union_workspace_bytes(max_visible_keys). With `stats` the call adds to layer
 * 0's counters.
 */
void dsa_stage_selected_union(const Tensor& selected, const Tensor& counts,
                              const Tensor& table_rows, const DsaKvLayerView& kv,
                              std::uint32_t max_visible_keys, const DsaStagingRegion& region,
                              bool stats, WorkspaceArena& workspace, Tensor& rewritten,
                              cudaStream_t stream);

[[nodiscard]] std::size_t dsa_stage_selected_union_workspace_bytes(std::uint32_t max_visible_keys);

/**
 * Copies the selected blocks of a decode/verify call of W columns of each of B lanes into layer
 * `layer`'s part of the region and rewrites the selection onto it. `selected` I32
 * [max_selected, W, B] and `counts` I32 [W, B] follow dsa_select's contract: the entries of a
 * column are distinct cache positions in ascending order (a count above max_selected, entries out
 * of order, or a table row outside [0, region.table_rows), traps: the device context is lost
 * rather than a read past the selection). `cache_positions` I32 [W, B], `table_rows` I32 [B]
 * (distinct rows). `rewritten` (I32 shaped like `selected`, not aliasing it) receives, for every
 * column (w, b) and entry j < counts[w, b],
 *
 *   rewritten[j, w, b] = slot * 4 + (selected[j, w, b] & 3)
 *
 * where the region rows of `slot` hold, when the call completes, the K/V rows of block
 * selected[j, w, b] / 4 of lane b's table row in `kv`. Entries past a count are not written. Then
 * dsa_attention(q, rewritten, counts, region.table_row[0, B), region.pages, ...) equals
 * dsa_attention(q, selected, counts, table_rows, kv, ...) bit for bit.
 *
 * State: a block of lane b wholly before its window's first position p0(b) = cache_positions[0, b]
 * is cacheable. It maps to the set of 4 slots (ways) starting at slot 4 * ((block + row *
 * (cache_blocks / 32)) % (cache_blocks / 4)) of the layer (row = table_rows[b]; lanes share the
 * layer's sets). Columns of the call asking for the same block of the same row share its way;
 * otherwise the block takes the way holding its tag (generation << 32 | key), else the way of the
 * set least recently claimed, and is copied only when that way's tag differs. A cacheable block
 * whose set's ways other blocks all claimed in this call, and every block that is not cacheable,
 * is copied into the overflow (W * B * max_selected <= overflow_blocks). The call advances the
 * layer's epoch, records each lane's p0 for its row, and starts a new generation (forgetting every
 * cached block of the layer) when some lane's p0 is below its row's previous call's (the caller
 * may then have rewritten committed rows of the row). Cached bytes are trusted: the caller calls
 * dsa_staging_invalidate whenever K/V bytes of a cacheable block of a table row change or a table
 * row maps another sequence, before the next call. No host metadata: graph-capturable.
 */
void dsa_stage_selected_blocks(const Tensor& selected, const Tensor& counts,
                               const Tensor& cache_positions, const Tensor& table_rows,
                               const DsaKvLayerView& kv, const DsaStagingRegion& region,
                               std::int32_t layer, bool stats, Tensor& rewritten,
                               cudaStream_t stream);

/** Sets every tag of every layer to -1 (enqueued on `stream`). */
void dsa_staging_invalidate(const DsaStagingRegion& region, cudaStream_t stream);

} // namespace ninfer::ops
