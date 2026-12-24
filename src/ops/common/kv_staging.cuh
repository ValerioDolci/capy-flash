#pragma once

// Staging of paged K/V rows for an attention that reads selected positions (active KV in RAM,
// docs/maintainer/active-kv-in-ram.md): the kernels and launches behind qsa_stage_* and
// dsa_stage_*. They copy the K/V rows a call reads from (Host-resident) paged planes into a device
// staging region: whole pages for a prefill call (or the union of the call's selected blocks),
// selected 4-token blocks through a 4-way set-associative per-layer cache for a decode/verify call.
//
// An attention is described by a specification, the template argument of everything here:
//
//   Kv, Region         the paged view of a layer and its staging region (`pages` is a Kv)
//   planes()           the K/V planes of a Kv in copy order; an empty plane is skipped
//   heads(kv)          the K/V heads a page holds; kSingleHead: always one
//   same_storage(a, b) whether two views store the same rows
//   kGroupedSelection  the entries of a column come in aligned groups of four, each one block, so
//                      one warp owns a group; otherwise they ascend, and one warp owns an entry
//   kHits ...          the entries of a layer's statistics; kStatCount
//
// The public contracts are those of the Ops.

#include "core/arena.h"
#include "core/device.h" // CUDA_CHECK
#include "core/kv_staging.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::kv_staging {

inline constexpr int kRatio              = 4; // staging block: 4 tokens
inline constexpr int kBlocksPerPage      = kPagedKVPageSize / kRatio;
inline constexpr int kMaxPlanes          = 4; // K and V, codes and scales
inline constexpr int kBlockThreads       = 256;
inline constexpr int kPageThreads        = 256;
inline constexpr std::uint32_t kRowShift = 20; // tag = row << 20 | block

static_assert(kPagedKVPageSize % kRatio == 0);

struct Plane {
    const unsigned char* src; // source plane (UVA)
    unsigned char* dst;       // region plane
    std::int64_t src_page;    // bytes per page (all heads)
    std::int64_t dst_page;
    std::int32_t row_bytes; // bytes of one token row of one head
};

struct Planes {
    Plane p[kMaxPlanes];
    std::int32_t count;
    std::int32_t heads;
};

inline void require(bool condition, const char* op, const std::string& message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

// The source and region K/V planes of one layer, paired; both must share the storage.
template <class Spec>
Planes pair_planes(const typename Spec::Kv& kv, const typename Spec::Region& region,
                   const char* op) {
    require(Spec::same_storage(kv, region.pages), op, "the region does not match the KV profile");
    Planes out{};
    out.heads = Spec::heads(kv);
    for (const auto plane : Spec::planes()) {
        const Tensor& src = kv.*plane;
        const Tensor& dst = region.pages.*plane;
        if (src.data == nullptr) {
            require(dst.data == nullptr, op, "a region plane has no source plane");
            continue;
        }
        require(dst.data != nullptr && src.dtype == dst.dtype && src.ne[0] == dst.ne[0] &&
                    src.ne[1] == kPagedKVPageSize && dst.ne[1] == kPagedKVPageSize &&
                    src.ne[2] == out.heads && dst.ne[2] == out.heads,
                op, "a region plane does not match its source plane");
        Plane& p    = out.p[out.count++];
        p.src       = static_cast<const unsigned char*>(src.data);
        p.dst       = static_cast<unsigned char*>(dst.data);
        p.src_page  = static_cast<std::int64_t>(src.nb[3]);
        p.dst_page  = static_cast<std::int64_t>(dst.nb[3]);
        p.row_bytes = static_cast<std::int32_t>(src.nb[1]);
        require((kRatio * p.row_bytes) % 8 == 0 &&
                    p.src_page ==
                        static_cast<std::int64_t>(p.row_bytes) * kPagedKVPageSize * out.heads &&
                    p.dst_page == p.src_page,
                op, "plane rows are not page-major multiples of 8 bytes per block");
    }
    require(out.count >= 2, op, "the layer has no K/V planes");
    return out;
}

// Copies `bytes` (a multiple of 8, both ends 8-byte aligned; 16 when both allow) with `lanes`
// threads starting at `lane`.
__device__ __forceinline__ void copy_bytes(unsigned char* dst, const unsigned char* src,
                                           std::int32_t bytes, int lane, int lanes) {
    if ((bytes & 15) == 0 &&
        ((reinterpret_cast<std::uintptr_t>(dst) | reinterpret_cast<std::uintptr_t>(src)) & 15) ==
            0) {
        const auto* s = reinterpret_cast<const uint4*>(src);
        auto* d       = reinterpret_cast<uint4*>(dst);
        for (int i = lane; i < bytes / 16; i += lanes) { d[i] = __ldcs(s + i); }
    } else {
        const auto* s = reinterpret_cast<const uint2*>(src);
        auto* d       = reinterpret_cast<uint2*>(dst);
        for (int i = lane; i < bytes / 8; i += lanes) { d[i] = __ldcs(s + i); }
    }
}

// Copies block `block` of the block-table row `row` into region slot `slot`, every plane and head.
template <class Spec>
__device__ __forceinline__ void copy_block(const Planes& planes, const std::int32_t* row,
                                           std::int32_t block, std::int32_t slot, int lane) {
    const std::int32_t first_token = block * kRatio;
    const std::int32_t physical    = row[first_token >> 6];
    const std::int32_t src_row     = first_token & (kPagedKVPageSize - 1);
    const std::int32_t dst_page    = slot / kBlocksPerPage;
    const std::int32_t dst_row     = (slot % kBlocksPerPage) * kRatio;
    for (int i = 0; i < planes.count; ++i) {
        const Plane& p = planes.p[i];
        for (int h = 0; h < (Spec::kSingleHead ? 1 : planes.heads); ++h) {
            const std::int64_t src =
                p.src_page * physical +
                static_cast<std::int64_t>(h * kPagedKVPageSize + src_row) * p.row_bytes;
            const std::int64_t dst =
                p.dst_page * dst_page +
                static_cast<std::int64_t>(h * kPagedKVPageSize + dst_row) * p.row_bytes;
            copy_bytes(p.dst + dst, p.src + src, kRatio * p.row_bytes, lane, 32);
        }
    }
}

struct PageArgs {
    Planes planes;
    const std::int32_t* cache; // [W]
    const std::int32_t* valid; // null or [1]
    std::int32_t width;
    const std::int32_t* table; // the block tables [stride, rows]
    const std::int32_t* table_rows;
    std::int32_t table_stride;
    long long* tags;
    std::int32_t tag_count;
    long long* stats; // null or layer 0's [Spec::kStatCount]
};

// CTA (page, plane): copies one whole page of one plane (every head) when the page is visible.
template <class Spec>
__global__ void __launch_bounds__(kPageThreads) stage_pages_kernel(PageArgs a) {
    __shared__ std::int32_t visible_pages;
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        const std::int32_t valid = a.valid == nullptr ? a.width : max(0, min(a.width, a.valid[0]));
        std::int32_t last        = -1;
        for (std::int32_t w = 0; w < valid; ++w) { last = max(last, a.cache[w]); }
        visible_pages = (last + kPagedKVPageSize) / kPagedKVPageSize; // pages of [0, last]
    }
    __syncthreads();
    // Every staged byte replaces cached blocks: forget them all (CTA-strided, any order).
    for (std::int32_t i =
             static_cast<std::int32_t>(blockIdx.y * gridDim.x + blockIdx.x) * kPageThreads + tid;
         i < a.tag_count; i += static_cast<std::int32_t>(gridDim.x * gridDim.y) * kPageThreads) {
        a.tags[i] = -1LL;
    }
    const std::int32_t page = static_cast<std::int32_t>(blockIdx.x);
    if (page >= visible_pages || static_cast<int>(blockIdx.y) >= a.planes.count) { return; }
    const Plane& p          = a.planes.p[blockIdx.y];
    const std::int32_t* row = a.table + static_cast<std::int64_t>(a.table_rows[0]) * a.table_stride;
    const std::int32_t physical = row[page];
    copy_bytes(p.dst + p.dst_page * page, p.src + p.src_page * physical,
               static_cast<std::int32_t>(p.src_page), tid, kPageThreads);
    if (a.stats != nullptr && blockIdx.y == 0 && tid == 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&a.stats[Spec::kPages]), 1ULL);
        if (page == 0) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&a.stats[Spec::kPageCalls]), 1ULL);
        }
    }
}

// The decode cache's set associativity: the blocks of one call that map to one set share its
// ways. require_region keeps cache_blocks a multiple of 16, so the sets are whole.
inline constexpr int kStagingWays = 4;
static_assert(16 % kStagingWays == 0);

// The extent of a decode/verify call: `width` = `lane_width` * `lanes` columns.
template <bool kGrouped>
struct CallExtent {
    std::int32_t max_selected;
    std::int32_t width;
    std::int32_t lane_width; // W
    std::int32_t lanes;      // B
};

template <>
struct CallExtent<true> {
    std::int32_t max_selected;
    std::int32_t width;
    std::int32_t lane_width; // W
    std::int32_t lanes;      // B
    std::int32_t groups;     // ceil(max_selected / 4)
};

template <class Spec>
struct BlockArgs {
    Planes planes;
    const std::int32_t* selected; // [max_selected, W, B]
    const std::int32_t* counts;   // [W, B]
    CallExtent<Spec::kGroupedSelection> call;
    const std::int32_t* cache; // [W, B]
    const std::int32_t* tables;
    const std::int32_t* table_rows; // [B]
    std::int32_t table_stride;
    std::int32_t row_count;     // region.table_rows
    long long* tags;            // this layer's [cache_blocks]
    unsigned long long* claims; // this layer's [cache_blocks]
    std::int32_t* counters;     // this layer's [kKvStagingCounterWords]
    std::int32_t* row_starts;   // this layer's [row_count]
    long long* stats;           // null or this layer's [Spec::kStatCount]
    std::int32_t cache_blocks;
    std::int32_t cache_base;    // global slot of this layer's first cache slot
    std::int32_t overflow_base; // global slot of the overflow area
    std::int32_t overflow_blocks;
    std::int32_t* out;
};

__device__ __forceinline__ void count(long long* stats, int which) {
    if (stats != nullptr) { atomicAdd(reinterpret_cast<unsigned long long*>(&stats[which]), 1ULL); }
}

// One warp per block a column names: per group of four entries, or per entry, where the warp of the
// block's first entry places the block and rewrites the block's entries and the others return.
template <class Spec>
__global__ void __launch_bounds__(kBlockThreads) stage_blocks_kernel(BlockArgs<Spec> a) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    std::int32_t column, warp; // the warp's column and its place in it
    if constexpr (Spec::kGroupedSelection) {
        const std::int32_t unit =
            static_cast<std::int32_t>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
        column = unit / a.call.groups;
        warp   = unit - column * a.call.groups;
    } else {
        const std::int64_t unit =
            (static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
        column = static_cast<std::int32_t>(unit / a.call.max_selected);
        warp   = static_cast<std::int32_t>(unit -
                                           static_cast<std::int64_t>(column) * a.call.max_selected);
    }
    const std::uint32_t epoch = static_cast<std::uint32_t>(a.counters[0]);
    // A row whose first position went back (a truncation without a new binding, MTP drafts
    // rewriting the previous round's positions) may rewrite positions cached earlier: a new
    // generation forgets every cached block. Every CTA reads the same previous values; only the
    // last CTA updates them.
    std::uint32_t went_back = 0;
    for (std::int32_t b = 0; b < a.call.lanes; ++b) {
        const std::int32_t row = a.table_rows[b];
        if (row < 0 || row >= a.row_count) { __trap(); }
        const std::int32_t previous_first = a.row_starts[row] - 1;
        if (previous_first >= 0 && a.cache[b * a.call.lane_width] < previous_first) {
            went_back = 1;
        }
    }
    const auto generation = static_cast<std::uint32_t>(a.counters[4]) + went_back;
    if (column < a.call.width) {
        const std::int32_t entry = Spec::kGroupedSelection ? warp * kRatio : warp; // its first
        const std::int32_t n     = a.counts[column];
        // The selection never holds more than max_selected entries: a larger count is a caller bug.
        if (n > a.call.max_selected) { __trap(); }
        const std::int32_t* list =
            a.selected + static_cast<std::int64_t>(column) * a.call.max_selected;
        bool places;
        std::int32_t block;
        if constexpr (Spec::kGroupedSelection) {
            places = entry < n;
            block  = places ? list[entry] >> 2 : 0;
        } else {
            const std::int32_t index    = entry < n ? list[entry] : 0;
            const std::int32_t previous = entry > 0 && entry < n ? list[entry - 1] : -1;
            if (entry < n && previous >= index) { __trap(); } // distinct and ascending
            block  = index >> 2;
            places = entry < n && (previous < 0 || (previous >> 2) != block);
        }
        if (places) {
            const std::int32_t owner          = column / a.call.lane_width;
            const std::int32_t row            = a.table_rows[owner];
            const std::int32_t first_position = a.cache[owner * a.call.lane_width];
            std::int32_t slot                 = 0;
            int copy                          = 0;
            if (lane == 0) {
                // Committed and complete: wholly before the lane's window.
                const bool cacheable = kRatio * block + (kRatio - 1) < first_position;
                int outcome          = Spec::kUncacheable;
                if (cacheable) {
                    // W-way set: a way claimed this call with this key (shared) or holding its
                    // tag (hit), else the least recently claimed way the call has not claimed
                    // (claims keep the epoch of their last call); overflow only when every way
                    // of the set is claimed this call by other blocks.
                    const auto key = (static_cast<std::uint32_t>(row) << kRowShift) |
                                     static_cast<std::uint32_t>(block);
                    constexpr int W         = kStagingWays;
                    const std::int32_t sets = a.cache_blocks / W;
                    const std::int32_t set =
                        static_cast<std::int32_t>((static_cast<std::int64_t>(block) +
                                                   static_cast<std::int64_t>(row) * (sets / 8)) %
                                                  sets);
                    const std::int32_t base = set * W;
                    const unsigned long long want =
                        (static_cast<unsigned long long>(epoch) << 32) | key;
                    const long long tag = static_cast<long long>(
                        (static_cast<unsigned long long>(generation) << 32) | key);
                    unsigned long long seen[kStagingWays];
                    int order[kStagingWays];
                    int shared_way = -1, hit_way = -1;
                    for (int w = 0; w < W; ++w) {
                        seen[w] =
                            *reinterpret_cast<volatile unsigned long long*>(a.claims + base + w);
                        if (static_cast<std::uint32_t>(seen[w] >> 32) == epoch) {
                            if (static_cast<std::uint32_t>(seen[w]) == key) { shared_way = w; }
                        } else if (hit_way < 0 && a.tags[base + w] == tag) {
                            hit_way = w;
                        }
                    }
                    outcome = Spec::kCollisions;
                    if (shared_way >= 0) {
                        outcome = Spec::kShared;
                        slot    = a.cache_base + base + shared_way;
                    } else {
                        const int first_free = hit_way >= 0 ? 1 : 0;
                        int k                = 0;
                        if (hit_way >= 0) { order[k++] = hit_way; }
                        for (int w = 0; w < W; ++w) {
                            if (w != hit_way) { order[k++] = w; }
                        }
                        for (int i = first_free + 1; i < k; ++i) { // oldest claim first
                            const int w = order[i];
                            int j       = i;
                            while (j > first_free &&
                                   static_cast<std::uint32_t>(seen[order[j - 1]] >> 32) >
                                       static_cast<std::uint32_t>(seen[w] >> 32)) {
                                order[j] = order[j - 1];
                                --j;
                            }
                            order[j] = w;
                        }
                        bool done = false;
                        for (int i = 0; i < k && !done; ++i) {
                            const int w                = order[i];
                            unsigned long long* word   = a.claims + base + w;
                            unsigned long long current = seen[w];
                            for (;;) {
                                if (static_cast<std::uint32_t>(current >> 32) == epoch) {
                                    if (static_cast<std::uint32_t>(current) == key) {
                                        outcome = Spec::kShared;
                                        slot    = a.cache_base + base + w;
                                        done    = true;
                                    }
                                    break; // another block took this way this call: next way
                                }
                                const unsigned long long previous_claim =
                                    atomicCAS(word, current, want);
                                if (previous_claim == current) {
                                    if (a.tags[base + w] == tag) {
                                        outcome = Spec::kHits;
                                    } else {
                                        outcome          = Spec::kMisses;
                                        a.tags[base + w] = tag;
                                    }
                                    slot = a.cache_base + base + w;
                                    done = true;
                                    break;
                                }
                                current = previous_claim;
                            }
                        }
                    }
                }
                if (outcome == Spec::kUncacheable || outcome == Spec::kCollisions) {
                    const std::int32_t k = atomicAdd(&a.counters[2], 1);
                    if (k >= a.overflow_blocks) { __trap(); } // sized for every block a call names
                    slot = a.overflow_base + k;
                }
                copy = outcome == Spec::kMisses || outcome == Spec::kUncacheable ||
                       outcome == Spec::kCollisions;
                count(a.stats, outcome);
            }
            slot = __shfl_sync(0xffffffffU, slot, 0);
            copy = __shfl_sync(0xffffffffU, copy, 0);
            if (copy != 0) {
                copy_block<Spec>(a.planes,
                                 a.tables + static_cast<std::int64_t>(row) * a.table_stride, block,
                                 slot, lane);
            }
            // The block's entries: this one and up to three that follow it.
            if (lane < kRatio && entry + lane < n) {
                const std::int32_t following = list[entry + lane];
                const bool same_block        = (following >> 2) == block;
                // Groups are whole blocks, then the tail: a group is one block.
                if (Spec::kGroupedSelection && !same_block) { __trap(); }
                if (same_block) {
                    a.out[static_cast<std::int64_t>(column) * a.call.max_selected + entry + lane] =
                        slot * kRatio + (following & (kRatio - 1));
                }
            }
        }
    }
    // The last CTA ends the call: next epoch, overflow cursor back to zero.
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const int done = atomicAdd(&a.counters[1], 1);
        if (done == static_cast<int>(gridDim.x) - 1) {
            a.counters[1] = 0;
            a.counters[2] = 0;
            for (std::int32_t b = 0; b < a.call.lanes; ++b) {
                a.row_starts[a.table_rows[b]] = a.cache[b * a.call.lane_width] + 1;
            }
            a.counters[4] = static_cast<std::int32_t>(generation & 0x7FFFFFFFU);
            a.counters[0] = static_cast<std::int32_t>(epoch + 1U == 0U ? 1U : epoch + 1U);
            if (a.stats != nullptr) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&a.stats[Spec::kBlockCalls]), 1ULL);
            }
            __threadfence();
        }
    }
}

template <class Spec>
void require_region(const typename Spec::Region& region, const char* op) {
    require(
        region.layers > 0 && region.cache_blocks > 0 && region.cache_blocks % 16 == 0 &&
            region.overflow_blocks > 0 && region.overflow_blocks % 16 == 0 &&
            region.tags.dtype == DType::I64 &&
            region.tags.numel() == static_cast<std::int64_t>(region.layers) * region.cache_blocks &&
            region.claims.dtype == DType::I64 && region.claims.numel() == region.tags.numel() &&
            region.counters.dtype == DType::I32 &&
            region.counters.numel() ==
                static_cast<std::int64_t>(region.layers) * kKvStagingCounterWords &&
            region.stats.dtype == DType::I64 &&
            region.stats.numel() == static_cast<std::int64_t>(region.layers) * Spec::kStatCount &&
            region.table_rows > 0 && region.table_rows <= (1 << (32 - kRowShift)) &&
            region.table_row.dtype == DType::I32 && region.table_row.numel() == region.table_rows &&
            region.row_starts.dtype == DType::I32 &&
            region.row_starts.numel() ==
                static_cast<std::int64_t>(region.layers) * region.table_rows &&
            (region.pages.*Spec::planes()[0]).ne[3] == region.total_pages() &&
            region.pages.block_tables.numel() == region.total_pages(),
        op, "staging region is inconsistent");
}

template <class Spec>
void stage_visible_pages(const char* op, const typename Spec::Kv& kv, const Tensor& cache_positions,
                         const Tensor& valid_columns, const Tensor& table_rows,
                         std::uint32_t max_visible_keys, const typename Spec::Region& region,
                         bool stats, cudaStream_t stream) {
    require_region<Spec>(region, op);
    require(cache_positions.dtype == DType::I32 && cache_positions.numel() > 0 &&
                cache_positions.numel() == cache_positions.ne[0],
            op, "cache positions must be I32 [W,1]");
    require(table_rows.dtype == DType::I32 && table_rows.numel() == 1, op, "one lane only");
    const std::int64_t pages_bound =
        (static_cast<std::int64_t>(max_visible_keys) + kPagedKVPageSize - 1) / kPagedKVPageSize;
    require(max_visible_keys > 0 && pages_bound <= region.total_pages(), op,
            "the visible extent exceeds the staging region");
    PageArgs a{};
    a.planes       = pair_planes<Spec>(kv, region, op);
    a.cache        = static_cast<const std::int32_t*>(cache_positions.data);
    a.valid        = valid_columns.data == nullptr ? nullptr
                                                   : static_cast<const std::int32_t*>(valid_columns.data);
    a.width        = cache_positions.ne[0];
    a.table        = static_cast<const std::int32_t*>(kv.block_tables.data);
    a.table_rows   = static_cast<const std::int32_t*>(table_rows.data);
    a.table_stride = kv.block_tables.ne[0];
    a.tags         = static_cast<long long*>(region.tags.data);
    a.tag_count    = static_cast<std::int32_t>(region.tags.numel());
    a.stats        = stats ? static_cast<long long*>(region.stats.data) : nullptr;
    stage_pages_kernel<Spec>
        <<<dim3(static_cast<unsigned>(pages_bound), static_cast<unsigned>(a.planes.count)),
           kPageThreads, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

// Warps of stage_blocks_kernel per column, and so the most blocks a column names.
template <class Spec>
std::int32_t column_warps(std::int32_t max_selected) {
    return Spec::kGroupedSelection ? (max_selected + kRatio - 1) / kRatio : max_selected;
}

template <class Spec>
void stage_selected_blocks(const char* op, const Tensor& selected, const Tensor& counts,
                           const Tensor& cache_positions, const Tensor& table_rows,
                           const typename Spec::Kv& kv, const typename Spec::Region& region,
                           std::int32_t layer, bool stats, Tensor& rewritten, cudaStream_t stream) {
    require_region<Spec>(region, op);
    require(layer >= 0 && layer < region.layers, op, "layer out of range");
    require(selected.dtype == DType::I32 && selected.ne[3] == 1 && selected.is_contiguous(), op,
            "selected must be I32 [max_selected,W,B]");
    const std::int32_t lane_width = selected.ne[1];
    const std::int32_t lanes      = selected.ne[2];
    const std::int32_t width      = lane_width * lanes;
    const std::int64_t warps =
        static_cast<std::int64_t>(width) * column_warps<Spec>(selected.ne[0]);
    require(lanes >= 1 && lanes <= region.table_rows, op, "more lanes than the region's rows");
    require(counts.dtype == DType::I32 && counts.numel() == width, op, "counts must be [W,B]");
    require(cache_positions.dtype == DType::I32 && cache_positions.numel() == width, op,
            "cache positions must be [W,B]");
    require(table_rows.dtype == DType::I32 && table_rows.numel() == lanes, op,
            "table rows must be [B]");
    require(rewritten.dtype == DType::I32 && rewritten.numel() == selected.numel() &&
                rewritten.data != selected.data && rewritten.is_contiguous(),
            op, "rewritten must be a distinct I32 tensor shaped like selected");
    require(warps <= region.overflow_blocks, op,
            "the overflow area cannot hold every block the call may name");
    BlockArgs<Spec> a{};
    a.planes            = pair_planes<Spec>(kv, region, op);
    a.selected          = static_cast<const std::int32_t*>(selected.data);
    a.counts            = static_cast<const std::int32_t*>(counts.data);
    a.call.max_selected = selected.ne[0];
    a.call.width        = width;
    a.call.lane_width   = lane_width;
    a.call.lanes        = lanes;
    if constexpr (Spec::kGroupedSelection) { a.call.groups = column_warps<Spec>(selected.ne[0]); }
    a.cache        = static_cast<const std::int32_t*>(cache_positions.data);
    a.tables       = static_cast<const std::int32_t*>(kv.block_tables.data);
    a.table_rows   = static_cast<const std::int32_t*>(table_rows.data);
    a.table_stride = kv.block_tables.ne[0];
    a.row_count    = region.table_rows;
    a.tags         = static_cast<long long*>(region.tags.data) +
             static_cast<std::int64_t>(layer) * region.cache_blocks;
    a.claims = static_cast<unsigned long long*>(region.claims.data) +
               static_cast<std::int64_t>(layer) * region.cache_blocks;
    a.counters = static_cast<std::int32_t*>(region.counters.data) + kKvStagingCounterWords * layer;
    a.row_starts = static_cast<std::int32_t*>(region.row_starts.data) +
                   static_cast<std::int64_t>(layer) * region.table_rows;
    a.stats           = stats ? static_cast<long long*>(region.stats.data) +
                          static_cast<std::int64_t>(layer) * Spec::kStatCount
                              : nullptr;
    a.cache_blocks    = region.cache_blocks;
    a.cache_base      = layer * region.cache_blocks;
    a.overflow_base   = region.layers * region.cache_blocks;
    a.overflow_blocks = region.overflow_blocks;
    a.out             = static_cast<std::int32_t*>(rewritten.data);
    const auto blocks = static_cast<unsigned>((warps * 32 + kBlockThreads - 1) / kBlockThreads);
    stage_blocks_kernel<Spec><<<blocks, kBlockThreads, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

inline constexpr int kUnionScanThreads = 1024;

// One thread per selection entry of a prefill call: marks the entry's block in the bitmap.
template <class Spec>
__global__ void mark_union_kernel(const std::int32_t* selected, const std::int32_t* counts,
                                  std::int32_t max_selected, std::int32_t width,
                                  std::uint32_t* bitmap, std::int32_t bitmap_blocks) {
    const std::int64_t i      = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int32_t column = static_cast<std::int32_t>(i / max_selected);
    const std::int32_t entry  = static_cast<std::int32_t>(i % max_selected);
    if (column >= width) { return; }
    const std::int32_t n = counts[column];
    if (n > max_selected) { __trap(); } // the selection's contract
    if (entry >= n) { return; }
    const std::int32_t block = selected[i] >> 2;
    if (block < 0 || block >= bitmap_blocks) { __trap(); } // beyond the launch envelope
    atomicOr(&bitmap[block >> 5], 1U << (block & 31));
}

// One CTA: exclusive prefix of the bitmap's popcounts (each block's slot is the marked blocks
// before it); traps when the union exceeds the region.
template <class Spec>
__global__ void __launch_bounds__(kUnionScanThreads)
    scan_union_kernel(const std::uint32_t* bitmap, std::int32_t words, std::uint32_t* prefix,
                      std::int64_t capacity, long long* stats) {
    __shared__ std::uint32_t partial[kUnionScanThreads];
    const int tid            = static_cast<int>(threadIdx.x);
    const std::int32_t per   = (words + kUnionScanThreads - 1) / kUnionScanThreads;
    const std::int32_t begin = tid * per;
    const std::int32_t end   = min(words, begin + per);
    std::uint32_t local      = 0;
    for (std::int32_t w = begin; w < end; ++w) { local += __popc(bitmap[w]); }
    partial[tid] = local;
    __syncthreads();
    for (int offset = 1; offset < kUnionScanThreads; offset <<= 1) {
        const std::uint32_t add = tid >= offset ? partial[tid - offset] : 0U;
        __syncthreads();
        partial[tid] += add;
        __syncthreads();
    }
    std::uint32_t running = partial[tid] - local; // exclusive
    for (std::int32_t w = begin; w < end; ++w) {
        prefix[w] = running;
        running += __popc(bitmap[w]);
    }
    if (tid == kUnionScanThreads - 1) {
        if (static_cast<std::int64_t>(partial[tid]) > capacity) { __trap(); }
        if (stats != nullptr) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats[Spec::kUnionCalls]), 1ULL);
            atomicAdd(reinterpret_cast<unsigned long long*>(&stats[Spec::kUnionStaged]),
                      static_cast<unsigned long long>(partial[tid]));
        }
    }
}

struct UnionCopyArgs {
    Planes planes;
    const std::uint32_t* bitmap;
    const std::uint32_t* prefix;
    std::int32_t words;
    const std::int32_t* tables;
    const std::int32_t* table_rows;
    std::int32_t table_stride;
};

// One warp per bitmap word: copies the word's marked blocks into their slots.
template <class Spec>
__global__ void __launch_bounds__(kBlockThreads) copy_union_kernel(UnionCopyArgs a) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::int32_t word =
        static_cast<std::int32_t>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (word >= a.words) { return; }
    std::uint32_t bits = a.bitmap[word];
    std::int32_t slot  = static_cast<std::int32_t>(a.prefix[word]);
    const std::int32_t* row =
        a.tables + static_cast<std::int64_t>(a.table_rows[0]) * a.table_stride;
    while (bits != 0U) {
        const int bit = __ffs(static_cast<int>(bits)) - 1;
        bits &= bits - 1U;
        const std::int32_t block = word * 32 + bit;
        copy_block<Spec>(a.planes, row, block, slot, lane);
        ++slot;
    }
}

// One thread per selection entry: rewrites it onto its block's slot.
template <class Spec>
__global__ void rewrite_union_kernel(const std::int32_t* selected, const std::int32_t* counts,
                                     std::int32_t max_selected, std::int32_t width,
                                     const std::uint32_t* bitmap, const std::uint32_t* prefix,
                                     std::int32_t* out) {
    const std::int64_t i      = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int32_t column = static_cast<std::int32_t>(i / max_selected);
    const std::int32_t entry  = static_cast<std::int32_t>(i % max_selected);
    if (column >= width || entry >= counts[column]) { return; }
    const std::int32_t index = selected[i];
    const std::int32_t block = index >> 2;
    const std::uint32_t below =
        bitmap[block >> 5] & ((1U << (block & 31)) - 1U); // marked blocks before it in its word
    const auto slot = static_cast<std::int32_t>(prefix[block >> 5] + __popc(below));
    out[i]          = slot * kRatio + (index & (kRatio - 1));
}

inline std::int32_t union_words(std::uint32_t max_visible_keys) {
    const std::uint64_t blocks =
        (static_cast<std::uint64_t>(max_visible_keys) + kRatio - 1) / kRatio;
    return static_cast<std::int32_t>((blocks + 31) / 32);
}

inline std::size_t selected_union_workspace_bytes(const char* op, std::uint32_t max_visible_keys) {
    require(max_visible_keys > 0, op, "empty envelope");
    // Bitmap and prefix, one 32-bit word per 32 blocks each, 256-byte aligned apart.
    const std::size_t words = static_cast<std::size_t>(union_words(max_visible_keys));
    return 2 * ((words * sizeof(std::uint32_t) + 255) / 256 * 256);
}

template <class Spec>
void stage_selected_union(const char* op, const Tensor& selected, const Tensor& counts,
                          const Tensor& table_rows, const typename Spec::Kv& kv,
                          std::uint32_t max_visible_keys, const typename Spec::Region& region,
                          bool stats, WorkspaceArena& workspace, Tensor& rewritten,
                          cudaStream_t stream) {
    require_region<Spec>(region, op);
    require(selected.dtype == DType::I32 && selected.ne[2] == 1 && selected.ne[3] == 1 &&
                selected.is_contiguous(),
            op, "selected must be I32 [max_selected,W,1]");
    const std::int32_t width = selected.ne[1];
    require(counts.dtype == DType::I32 && counts.numel() == width, op, "counts must be [W,1]");
    require(table_rows.dtype == DType::I32 && table_rows.numel() == 1, op, "one lane only");
    require(rewritten.dtype == DType::I32 && rewritten.numel() == selected.numel() &&
                rewritten.data != selected.data && rewritten.is_contiguous(),
            op, "rewritten must be a distinct I32 tensor shaped like selected");
    require(max_visible_keys > 0, op, "empty envelope");
    const std::int64_t capacity = region.total_blocks();
    const std::int64_t visible_blocks =
        (static_cast<std::int64_t>(max_visible_keys) + kRatio - 1) / kRatio;
    require(std::min(static_cast<std::int64_t>(width) * column_warps<Spec>(selected.ne[0]),
                     visible_blocks) <= capacity,
            op, "the region cannot hold every block the call may select");
    const std::int32_t words     = union_words(max_visible_keys);
    const std::size_t word_bytes = (static_cast<std::size_t>(words) * 4 + 255) / 256 * 256;
    auto scope                   = workspace.scope();
    auto* bitmap = static_cast<std::uint32_t*>(workspace.alloc_bytes(word_bytes).data);
    auto* prefix = static_cast<std::uint32_t*>(workspace.alloc_bytes(word_bytes).data);
    CUDA_CHECK(cudaMemsetAsync(bitmap, 0, word_bytes, stream));
    const std::int64_t entries = static_cast<std::int64_t>(selected.ne[0]) * width;
    const auto entry_blocks    = static_cast<unsigned>((entries + 255) / 256);
    const auto* sel            = static_cast<const std::int32_t*>(selected.data);
    const auto* cnt            = static_cast<const std::int32_t*>(counts.data);
    mark_union_kernel<Spec>
        <<<entry_blocks, 256, 0, stream>>>(sel, cnt, selected.ne[0], width, bitmap, words * 32);
    CUDA_CHECK(cudaGetLastError());
    long long* stats_layer0 = stats ? static_cast<long long*>(region.stats.data) : nullptr;
    scan_union_kernel<Spec>
        <<<1, kUnionScanThreads, 0, stream>>>(bitmap, words, prefix, capacity, stats_layer0);
    CUDA_CHECK(cudaGetLastError());
    // The copied blocks overwrite cache slots: forget them all.
    CUDA_CHECK(cudaMemsetAsync(region.tags.data, 0xFF, region.tags.bytes(), stream));
    UnionCopyArgs c{};
    c.planes               = pair_planes<Spec>(kv, region, op);
    c.bitmap               = bitmap;
    c.prefix               = prefix;
    c.words                = words;
    c.tables               = static_cast<const std::int32_t*>(kv.block_tables.data);
    c.table_rows           = static_cast<const std::int32_t*>(table_rows.data);
    c.table_stride         = kv.block_tables.ne[0];
    const auto copy_blocks = static_cast<unsigned>(
        (static_cast<std::int64_t>(words) * 32 + kBlockThreads - 1) / kBlockThreads);
    copy_union_kernel<Spec><<<copy_blocks, kBlockThreads, 0, stream>>>(c);
    CUDA_CHECK(cudaGetLastError());
    rewrite_union_kernel<Spec>
        <<<entry_blocks, 256, 0, stream>>>(sel, cnt, selected.ne[0], width, bitmap, prefix,
                                           static_cast<std::int32_t*>(rewritten.data));
    CUDA_CHECK(cudaGetLastError());
}

template <class Spec>
void invalidate(const char* op, const typename Spec::Region& region, cudaStream_t stream) {
    require_region<Spec>(region, op);
    CUDA_CHECK(cudaMemsetAsync(region.tags.data, 0xFF, region.tags.bytes(), stream));
}

} // namespace ninfer::ops::kv_staging
