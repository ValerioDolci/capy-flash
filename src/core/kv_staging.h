#pragma once

// The staging region of active KV in RAM (docs/maintainer/active-kv-in-ram.md), whatever the K/V
// planes of its attention: the state every staging call keeps, its place in the persistent layout
// and its first contents. An attention adds the planes: a region type of the Ops
// (QsaStagingRegion, DsaStagingRegion) is this state and a view of its pages.

#include "core/arena.h"
#include "core/layout.h"
#include "core/tensor.h"

#include <cstdint>
#include <functional>

namespace ninfer {

// Words of KvStagingState::counters per layer.
inline constexpr std::int32_t kKvStagingCounterWords = 8;

// The state of one device for `layers` attention layers and the `table_rows` KV table rows a call
// may name (one per concurrent request). A region is addressed in 4-token blocks: slot s occupies
// rows (s % 16) * 4 .. +3 of region page s / 16. Layer l's cache slots are
// [l * cache_blocks, (l + 1) * cache_blocks), shared by every table row; the overflow slots follow
// all layers, and page_blocks more follow those: only a call that stages whole pages writes them,
// so the owner may leave their K/V planes unbacked past the page extent of its next such call.
struct KvStagingState {
    Tensor table_row; // I32 [table_rows] = 0: the identity row, one entry per lane of a call
    // I64 [layers * cache_blocks]: (generation << 32 | key) of the block a slot holds, key =
    // table row << 20 | block index (table rows below 4096, blocks below 2^20); -1 = empty.
    Tensor tags;
    Tensor claims;   // I64 [layers * cache_blocks]: (epoch << 32 | key) of a call's claimant
    Tensor counters; // I32 [layers * kKvStagingCounterWords]: epoch, finished CTAs, overflow
                     // cursor, spare, generation, 3 spare words
    // I32 [layers * table_rows]: 1 + the first position of each table row's last decode/verify
    // call of the layer (0: none yet).
    Tensor row_starts;
    Tensor stats; // I64 [layers * the attention's statistics]
    std::int32_t layers          = 0;
    std::int32_t table_rows      = 1;
    std::int32_t cache_blocks    = 0; // per layer, a multiple of 16
    std::int32_t overflow_blocks = 0; // a multiple of 16
    std::int32_t page_blocks     = 0; // a multiple of 16

    // The blocks a selection may be staged into: the cache slots and the overflow.
    [[nodiscard]] std::int64_t total_blocks() const noexcept {
        return static_cast<std::int64_t>(layers) * cache_blocks + overflow_blocks;
    }

    // The pages whole pages may be staged into.
    [[nodiscard]] std::int32_t total_pages() const noexcept {
        return static_cast<std::int32_t>((total_blocks() + page_blocks) / 16);
    }
};

struct KvStagingSpec {
    std::uint32_t layers        = 0;
    std::int32_t table_rows     = 0;
    std::int32_t window         = 0; // columns of each lane of a decode/verify call
    std::int32_t column_blocks  = 0; // blocks a column's selection may name
    std::uint32_t cache_blocks  = 0; // per layer; 0: 4,096 (16k tokens)
    std::uint32_t region_tokens = 0; // the region holds at least one layer of this many tokens
    // Raises the pages (page_blocks) until whole pages of this many tokens fit; 0: none added.
    std::uint32_t page_tokens = 0;
    std::int32_t statistics   = 0; // counters per layer
};

struct KvStagingLayout {
    TensorRegion block_table; // identity I32 [pages, 1]
    TensorRegion table_row, tags, claims, counters, row_starts, stats;
    std::int32_t layers          = 0;
    std::int32_t table_rows      = 1;
    std::int32_t cache_blocks    = 0;
    std::int32_t overflow_blocks = 0;
    std::int32_t page_blocks     = 0;

    [[nodiscard]] std::int32_t fixed_pages() const noexcept {
        return static_cast<std::int32_t>(
            (static_cast<std::int64_t>(layers) * cache_blocks + overflow_blocks) / 16);
    }

    [[nodiscard]] std::int32_t total_pages() const noexcept {
        return fixed_pages() + page_blocks / 16;
    }

    [[nodiscard]] KvStagingState bind(DeviceSpan backing) const;
};

// Plans the region: `add_planes(pages)` adds the attention's K/V planes of that many pages, then
// come the identity table and the state. The overflow area holds every block a decode/verify call
// may name, and the cache grows past `cache_blocks` until the region holds `region_tokens`.
[[nodiscard]] KvStagingLayout
plan_kv_staging(LayoutBuilder& builder, const KvStagingSpec& spec,
                const std::function<void(std::int32_t pages)>& add_planes);

// The contents a new region starts from, on the current device: the identity `block_tables`, no
// cached block, epoch 1 (the zeroed claims never match).
void initialize_kv_staging(const KvStagingState& state, const Tensor& block_tables);

} // namespace ninfer
