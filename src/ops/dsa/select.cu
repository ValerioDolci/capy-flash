// ninfer::ops - dsa_select: lightning-indexer scores of every visible key from FP8 query and key
// codes (FP8 MMA, FP32 accumulation), then the exact top-k of each query column.
//
// The top-k stage (one-CTA radix select, and the split radix select for long rows of narrow
// passes) is copied from src/ops/sparse_attention/kernels.cu (qsa_topk_kernel and
// qsa_topk_split_*), with one key per block and no incomplete tail. The long rows of wide passes
// (prompt chunks) go through a filter first: see "Filtered top-k".
#include "core/device.h" // CUDA_CHECK
#include "core/pdl.cuh"
#include "ops/dsa/codec.cuh"
#include "ops/dsa/launch.h"
#include "ops/common/mma.cuh"
#include "ops/launcher/kernel_attr_once.h"

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
namespace {

using dsa::encode4;
using dsa::group_scale;
using dsa::warp_max;

// ---------------------------------------------------------------------------------------------
// Plan constants.

constexpr int kScoreThreads = 128; // four warps
constexpr int kChunkKeys    = 256; // keys per score CTA
// Keys per score CTA of a prompt chunk whose rows go through the filter, for passes that still fill
// the GPU with them: every CTA encodes the queries of its 16 columns first.
constexpr int kWideChunkKeys = 1024;
constexpr int kWideChunkCtas = 128; // the fewest a pass takes them with
constexpr int kKeyTile       = 8;   // keys per MMA (n = 8)
// One pass scores at most this many bytes, so a pass's rows stay in L2 for the top-k.
constexpr std::size_t kPassScoreBytes = std::size_t{16} << 20;
// 128^-1/2 * 4^-1/2 = 512^-1/2, the indexer softmax scale times the head-count scale.
constexpr float kWeightScale = 0.044194173824159216F;

struct SelectArgs {
    const std::uint16_t* index_query;
    const std::uint16_t* head_weights;
    const std::int32_t* cache_positions;
    const std::int32_t* valid_columns;
    const std::int32_t* table_rows;
    const std::int32_t* block_tables;
    const std::uint8_t* index_codes;
    const float* index_scales;
    float* scores;
    std::int32_t* selected;
    std::int32_t* counts;
    std::int64_t row_stride; // floats per score row
    std::int32_t table_stride;
    std::int32_t width;
    std::int32_t lanes;
    std::int32_t tile_columns;
    std::int32_t tiles_per_lane;
    std::int32_t tile_begin; // first tile of the pass
    std::int32_t top_k;
    std::int32_t split_min_keys; // rows longer than this go to the split top-k (0: none)
    // Filtered top-k: rows longer than split_min_keys whose word here is 0 are already selected.
    const std::uint32_t* filter_failed; // [slots] or null
};

// The query column of a pass slot (one score row per slot).
struct SlotColumn {
    std::int32_t column;
    std::int32_t visible;
    bool exists;
};

__device__ __forceinline__ SlotColumn slot_column(const SelectArgs& a, std::int32_t slot) {
    SlotColumn s{};
    const std::int32_t tile = a.tile_begin + slot / a.tile_columns;
    const std::int32_t lane = tile / a.tiles_per_lane;
    const std::int32_t w =
        (tile - lane * a.tiles_per_lane) * a.tile_columns + slot % a.tile_columns;
    s.exists = lane < a.lanes && w < a.width;
    if (!s.exists) { return s; }
    s.column        = w + a.width * lane;
    const bool live = a.valid_columns == nullptr || w < a.valid_columns[lane];
    s.visible       = live ? max(0, a.cache_positions[s.column] + 1) : 0;
    return s;
}

// ---------------------------------------------------------------------------------------------
// Scores.

__device__ __forceinline__ float bf16_value(std::uint16_t bits) {
    return __uint_as_float(static_cast<std::uint32_t>(bits) << 16);
}

// One CTA scores ChunkKeys keys for the columns of one tile (at most 4 * MTiles columns of one
// lane). MMA row r = 4 * column + head; the K dimension is permuted identically in A and B so that
// each thread reads 32 contiguous code bytes of its key: in k-step j, thread t supplies the code
// words 8t+2j and 8t+2j+1.
template <int MTiles, int Unroll, int ChunkKeys>
__global__ void __launch_bounds__(kScoreThreads) dsa_score_kernel(SelectArgs a) {
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    constexpr int kRows = 16 * MTiles;
    constexpr int kCols = 4 * MTiles;
    __shared__ std::uint32_t q_words[kRows][33];
    __shared__ float q_weight[kRows];
    __shared__ std::int32_t visible[kCols];
    __shared__ std::int32_t columns[kCols];

    const int tid                 = static_cast<int>(threadIdx.x);
    const int warp                = tid >> 5;
    const int lane                = tid & 31;
    const std::int32_t local_tile = static_cast<std::int32_t>(blockIdx.y);
    if (tid < kCols) {
        SlotColumn s{};
        if (tid < a.tile_columns) { s = slot_column(a, local_tile * a.tile_columns + tid); }
        visible[tid] = s.exists ? s.visible : 0;
        columns[tid] = s.exists ? s.column : -1;
    }
    __syncthreads();
    std::int32_t max_visible = 0;
#pragma unroll
    for (int c = 0; c < kCols; ++c) { max_visible = max(max_visible, visible[c]); }
    const std::int32_t key_begin = static_cast<std::int32_t>(blockIdx.x) * ChunkKeys;
    // Columns with at most top_k visible keys select them all without scores.
    if (key_begin >= max_visible || max_visible <= a.top_k) { return; }

    // FP8 query codes and weights w'_h = head_weight * q_scale * 512^-1/2.
    for (int r = warp; r < kRows; r += kScoreThreads / 32) {
        const int c        = r >> 2;
        std::uint32_t word = 0;
        float weight       = 0.0F;
        if (visible[c] > 0) {
            const std::int64_t row =
                static_cast<std::int64_t>(columns[c]) * kDsaIndexHeads + (r & 3);
            const uint2 raw =
                *reinterpret_cast<const uint2*>(a.index_query + row * kDsaIndexDim + lane * 4);
            const float x0 = __uint_as_float(raw.x << 16),
                        x1 = __uint_as_float(raw.x & 0xFFFF0000U);
            const float x2 = __uint_as_float(raw.y << 16),
                        x3 = __uint_as_float(raw.y & 0xFFFF0000U);
            const float amax =
                warp_max(fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))));
            const dsa::GroupScale s = group_scale(amax);
            word                    = encode4(x0, x1, x2, x3, s.inverse);
            weight = __fmul_rn(__fmul_rn(bf16_value(a.head_weights[row]), s.scale), kWeightScale);
        }
        q_words[r][lane] = word;
        if (lane == 0) { q_weight[r] = weight; }
    }
    __syncthreads();

    const int g = lane >> 2;
    const int t = lane & 3;
    std::uint32_t af[MTiles][4][4];
    float w_lo[MTiles], w_hi[MTiles];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            af[mt][j][0] = q_words[16 * mt + g][8 * t + 2 * j];
            af[mt][j][1] = q_words[16 * mt + g + 8][8 * t + 2 * j];
            af[mt][j][2] = q_words[16 * mt + g][8 * t + 2 * j + 1];
            af[mt][j][3] = q_words[16 * mt + g + 8][8 * t + 2 * j + 1];
        }
        w_lo[mt] = q_weight[16 * mt + g];
        w_hi[mt] = q_weight[16 * mt + g + 8];
    }

    const std::int32_t lane_b = (a.tile_begin + local_tile) / a.tiles_per_lane;
    const std::int32_t* table =
        a.block_tables + static_cast<std::int64_t>(a.table_rows[lane_b]) * a.table_stride;
    const std::int32_t chunk_end = min(key_begin + ChunkKeys, max_visible);
    constexpr int kTilesPerWarp  = ChunkKeys / kKeyTile / (kScoreThreads / 32);
    const bool writer            = (lane & 12) == 0; // head 0 of its row group

#pragma unroll 1
    for (int i0 = 0; i0 < kTilesPerWarp; i0 += Unroll) {
        uint4 lo[Unroll], hi[Unroll];
        float2 ks[Unroll];
        std::int32_t key0[Unroll];
#pragma unroll
        for (int u = 0; u < Unroll; ++u) {
            key0[u] = key_begin + (warp + (kScoreThreads / 32) * (i0 + u)) * kKeyTile;
            if (key0[u] < chunk_end) {
                // A tile lies in one page, whose entry exists because key0 is visible.
                const std::int64_t row =
                    static_cast<std::int64_t>(table[key0[u] >> 6]) * 64 + (key0[u] & 63);
                const std::uint8_t* codes = a.index_codes + (row + g) * kDsaIndexDim + 32 * t;
                lo[u]                     = __ldg(reinterpret_cast<const uint4*>(codes));
                hi[u]                     = __ldg(reinterpret_cast<const uint4*>(codes + 16));
                ks[u] = __ldg(reinterpret_cast<const float2*>(a.index_scales + row + 2 * t));
            }
        }
#pragma unroll
        for (int u = 0; u < Unroll; ++u) {
            if (key0[u] >= chunk_end) { break; }
            const std::uint32_t b[8] = {lo[u].x, lo[u].y, lo[u].z, lo[u].w,
                                        hi[u].x, hi[u].y, hi[u].z, hi[u].w};
            const std::int32_t k0    = key0[u] + 2 * t;
#pragma unroll
            for (int mt = 0; mt < MTiles; ++mt) {
                float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_fp8_e4m3(acc[0], acc[1], acc[2], acc[3], af[mt][j][0], af[mt][j][1],
                                 af[mt][j][2], af[mt][j][3], b[2 * j], b[2 * j + 1]);
                }
                float p[4] = {__fmul_rn(w_lo[mt], fmaxf(acc[0], 0.0F)),
                              __fmul_rn(w_lo[mt], fmaxf(acc[1], 0.0F)),
                              __fmul_rn(w_hi[mt], fmaxf(acc[2], 0.0F)),
                              __fmul_rn(w_hi[mt], fmaxf(acc[3], 0.0F))};
                // Sum the four heads of each column: (h0 + h1) + (h2 + h3).
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    p[i] = __fadd_rn(p[i], __shfl_xor_sync(0xFFFFFFFFU, p[i], 4));
                    p[i] = __fadd_rn(p[i], __shfl_xor_sync(0xFFFFFFFFU, p[i], 8));
                }
                if (!writer) { continue; }
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int c = 4 * mt + 2 * half + (g >> 2);
                    if (columns[c] < 0) { continue; }
                    float* row =
                        a.scores +
                        static_cast<std::int64_t>(local_tile * a.tile_columns + c) * a.row_stride;
                    // + 0 maps -0 to +0, so equal scores have equal order keys.
                    if (k0 < visible[c]) {
                        row[k0] = __fadd_rn(__fmul_rn(p[2 * half], ks[u].x), 0.0F);
                    }
                    if (k0 + 1 < visible[c]) {
                        row[k0 + 1] = __fadd_rn(__fmul_rn(p[2 * half + 1], ks[u].y), 0.0F);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Selection: exact top-k of one column's scores (copied from qsa_topk_kernel).

constexpr int kSelectThreads = 1024;
constexpr int kStagedKeys    = 20480; // 80 KiB of staged scores (plus one pad word per 32)

__device__ __forceinline__ std::int32_t staged_index(std::int32_t b) { return b + (b >> 5); }

constexpr std::size_t kStagedWords = kStagedKeys + kStagedKeys / 32;
constexpr int kRadixBins           = 2048;

__device__ __forceinline__ std::uint32_t order_key(float x) {
    const std::uint32_t bits = __float_as_uint(x);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

struct SelectShared {
    using Scan = cub::BlockScan<int, kSelectThreads>;
    typename Scan::TempStorage scan;
    int histogram[kRadixBins];
    std::uint32_t prefix;
    int remaining;
};

constexpr std::size_t kTopkSharedBytes = sizeof(SelectShared) + kStagedWords * 4;

// Radix digit passes: [31:21] 11 bits, [20:10] 11 bits, [9:0] 10 bits.
__device__ __forceinline__ void radix_pass(SelectShared& sh, const std::uint32_t* staged,
                                           const float* row, bool use_staged, std::int32_t keys,
                                           int shift, int bits, std::uint32_t mask) {
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < kRadixBins; i += kSelectThreads) { sh.histogram[i] = 0; }
    __syncthreads();
    const std::uint32_t prefix     = sh.prefix;
    const std::uint32_t digit_mask = (1u << bits) - 1u;
    const auto count               = [&](std::uint32_t key, bool live) {
        const bool counted    = live && (key & mask) == prefix;
        const unsigned voters = __ballot_sync(__activemask(), counted);
        if (counted) {
            const int digit      = static_cast<int>((key >> shift) & digit_mask);
            const unsigned peers = __match_any_sync(voters, digit);
            if ((tid & 31) == __ffs(peers) - 1) { atomicAdd(&sh.histogram[digit], __popc(peers)); }
        }
    };
    if (use_staged) {
        for (std::int32_t b = tid; b < keys; b += kSelectThreads) {
            count(staged[staged_index(b)], true);
        }
    } else {
        for (std::int32_t b = 4 * tid; b < keys; b += 4 * kSelectThreads) {
            const float4 v = reinterpret_cast<const float4*>(row)[b / 4];
            count(order_key(v.x), true);
            count(order_key(v.y), b + 1 < keys);
            count(order_key(v.z), b + 2 < keys);
            count(order_key(v.w), b + 3 < keys);
        }
    }
    __syncthreads();
    const int hi_bin = kRadixBins - 1 - 2 * tid;
    const int hi     = hi_bin < (1 << bits) ? sh.histogram[hi_bin] : 0;
    const int lo     = hi_bin - 1 < (1 << bits) ? sh.histogram[hi_bin - 1] : 0;
    int inclusive    = hi + lo;
    SelectShared::Scan(sh.scan).InclusiveSum(inclusive, inclusive);
    const int before = inclusive - hi - lo;
    const int need   = sh.remaining;
    __syncthreads();
    if (before < need && need <= before + hi) {
        sh.prefix    = prefix | (static_cast<std::uint32_t>(hi_bin) << shift);
        sh.remaining = need - before;
    } else if (before + hi < need && need <= before + hi + lo) {
        sh.prefix    = prefix | (static_cast<std::uint32_t>(hi_bin - 1) << shift);
        sh.remaining = need - before - hi;
    }
    __syncthreads();
}

// One CTA per pass slot.
__global__ void __launch_bounds__(kSelectThreads) dsa_topk_kernel(SelectArgs a) {
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    extern __shared__ __align__(16) std::uint8_t raw_shared[];
    SelectShared& sh = *reinterpret_cast<SelectShared*>(raw_shared);
    auto* staged     = reinterpret_cast<std::uint32_t*>(raw_shared + sizeof(SelectShared));

    const int tid           = static_cast<int>(threadIdx.x);
    const std::int32_t slot = static_cast<std::int32_t>(blockIdx.x);
    const SlotColumn col    = slot_column(a, slot);
    if (!col.exists) { return; }
    std::int32_t* selected  = a.selected + static_cast<std::int64_t>(col.column) * a.top_k;
    const std::int32_t keys = col.visible;
    if (keys <= a.top_k) {
        for (int i = tid; i < keys; i += kSelectThreads) { selected[i] = i; }
        if (tid == 0) { a.counts[col.column] = keys; }
        return;
    }
    if (a.split_min_keys > 0 && keys > a.split_min_keys &&
        (a.filter_failed == nullptr || a.filter_failed[slot] == 0)) {
        return; // the split's or the filter's row
    }
    const float* row      = a.scores + static_cast<std::int64_t>(slot) * a.row_stride;
    const bool use_staged = keys <= kStagedKeys;
    if (use_staged) {
        for (std::int32_t b = tid; b < keys; b += kSelectThreads) {
            staged[staged_index(b)] = order_key(row[b]);
        }
    }
    if (tid == 0) {
        sh.prefix    = 0;
        sh.remaining = a.top_k;
    }
    __syncthreads();
    radix_pass(sh, staged, row, use_staged, keys, 21, 11, 0u);
    radix_pass(sh, staged, row, use_staged, keys, 10, 11, 0xFFE00000u);
    radix_pass(sh, staged, row, use_staged, keys, 0, 10, 0xFFFFFC00u);
    const std::uint32_t threshold = sh.prefix;
    const int ties                = sh.remaining;

    const std::int32_t per   = ((keys + 4 * kSelectThreads - 1) / (4 * kSelectThreads)) * 4;
    const std::int32_t begin = min(keys, tid * per);
    const std::int32_t end   = min(keys, begin + per);
    const auto for_range     = [&](auto&& visit) {
        if (use_staged) {
            for (std::int32_t b = begin; b < end; ++b) { visit(b, staged[staged_index(b)]); }
            return;
        }
        for (std::int32_t b = begin; b < end; b += 4) {
            const float4 v = reinterpret_cast<const float4*>(row)[b / 4];
            visit(b, order_key(v.x));
            if (b + 1 < end) { visit(b + 1, order_key(v.y)); }
            if (b + 2 < end) { visit(b + 2, order_key(v.z)); }
            if (b + 3 < end) { visit(b + 3, order_key(v.w)); }
        }
    };
    int greater = 0, equal = 0;
    for_range([&](std::int32_t, std::uint32_t key) {
        greater += key > threshold;
        equal += key == threshold;
    });
    int greater_before = 0, equal_before = 0;
    SelectShared::Scan(sh.scan).ExclusiveSum(greater, greater_before);
    __syncthreads();
    SelectShared::Scan(sh.scan).ExclusiveSum(equal, equal_before);
    int taken_ties = max(0, min(equal, ties - equal_before));
    int out        = greater_before + min(equal_before, ties);
    for_range([&](std::int32_t b, std::uint32_t key) {
        bool take = key > threshold;
        if (!take && key == threshold && taken_ties > 0) {
            take = true;
            --taken_ties;
        }
        if (take) { selected[out++] = b; }
    });
    if (tid == 0) { a.counts[col.column] = a.top_k; }
}

// ---------------------------------------------------------------------------------------------
// Split top-k (copied from qsa_topk_split_*): the same radix selection over several CTAs per
// slot for long rows. Three digit passes build each slot's histogram in global memory (integer
// atomics, exact counts); the last CTA of a pass picks the digit as radix_pass does. A count and
// an emit kernel then write the selection in ascending key order, identical to dsa_topk_kernel's.

constexpr int kSplitTopkThreads           = 256;
constexpr int kSplitTopkKeys              = 2048; // keys per CTA and pass (a target)
constexpr int kMaxTopkSplits              = 64;
constexpr std::int32_t kSplitTopkMinKeys  = kStagedKeys;
constexpr std::int32_t kSplitTopkMaxSlots = 64;

struct TopkState {
    std::uint32_t prefix;
    std::int32_t remaining;
    std::uint32_t counter;
    std::uint32_t pad;
};

struct TopkSplitScratch {
    int* hist;        // [slots][kRadixBins]
    TopkState* state; // [slots]
    int* counts;      // [slots][kMaxTopkSplits][2]: greater, equal
};

std::size_t topk_split_scratch_bytes(std::int32_t slots) {
    return static_cast<std::size_t>(slots) *
           (kRadixBins * sizeof(int) + sizeof(TopkState) + 2 * kMaxTopkSplits * sizeof(int));
}

TopkSplitScratch topk_split_scratch(void* base, std::int32_t slots) {
    auto* p = static_cast<std::uint8_t*>(base);
    TopkSplitScratch s{};
    s.hist = reinterpret_cast<int*>(p);
    p += static_cast<std::size_t>(slots) * kRadixBins * sizeof(int);
    s.state = reinterpret_cast<TopkState*>(p);
    p += static_cast<std::size_t>(slots) * sizeof(TopkState);
    s.counts = reinterpret_cast<int*>(p);
    return s;
}

struct SplitColumn {
    SlotColumn col;
    std::int32_t slot;
    bool split;
};

__device__ __forceinline__ SplitColumn split_column(const SelectArgs& a) {
    SplitColumn out{};
    out.slot  = static_cast<std::int32_t>(blockIdx.y);
    out.col   = slot_column(a, out.slot);
    out.split = out.col.exists && out.col.visible > a.split_min_keys && out.col.visible > a.top_k;
    return out;
}

__device__ __forceinline__ void split_range(std::int32_t keys, std::int32_t chunk,
                                            std::int32_t& begin, std::int32_t& end) {
    begin = min(keys, static_cast<std::int32_t>(blockIdx.x) * chunk);
    end   = min(keys, begin + chunk);
}

template <int Pass>
__global__ void __launch_bounds__(kSplitTopkThreads)
    dsa_topk_split_hist_kernel(SelectArgs a, TopkSplitScratch s, std::int32_t chunk) {
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    constexpr int kShift          = Pass == 0 ? 21 : Pass == 1 ? 10 : 0;
    constexpr int kBits           = Pass == 2 ? 10 : 11;
    constexpr std::uint32_t kMask = Pass == 0 ? 0u : Pass == 1 ? 0xFFE00000u : 0xFFFFFC00u;
    const SplitColumn sc          = split_column(a);
    if (!sc.split) { return; }
    __shared__ int hist[kRadixBins];
    __shared__ bool last;
    const int tid    = static_cast<int>(threadIdx.x);
    TopkState* st    = s.state + sc.slot;
    int* ghist       = s.hist + static_cast<std::int64_t>(sc.slot) * kRadixBins;
    const float* row = a.scores + static_cast<std::int64_t>(sc.slot) * a.row_stride;
    for (int i = tid; i < kRadixBins; i += kSplitTopkThreads) { hist[i] = 0; }
    const std::uint32_t prefix =
        Pass == 0 ? 0u : *reinterpret_cast<volatile std::uint32_t*>(&st->prefix);
    __syncthreads();
    std::int32_t begin = 0, end = 0;
    split_range(sc.col.visible, chunk, begin, end);
    constexpr std::uint32_t kDigitMask = (1u << kBits) - 1u;
    for (std::int32_t b = begin + tid; b < end; b += kSplitTopkThreads) {
        const std::uint32_t key = order_key(row[b]);
        if ((key & kMask) == prefix) {
            atomicAdd(&hist[static_cast<int>((key >> kShift) & kDigitMask)], 1);
        }
    }
    __syncthreads();
    for (int i = tid; i < (1 << kBits); i += kSplitTopkThreads) {
        if (hist[i] != 0) { atomicAdd(&ghist[i], hist[i]); }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) { last = atomicAdd(&st->counter, 1u) == gridDim.x - 1; }
    __syncthreads();
    if (!last) { return; }
    __threadfence();
    for (int i = tid; i < kRadixBins; i += kSplitTopkThreads) {
        hist[i] = i < (1 << kBits) ? *reinterpret_cast<volatile int*>(&ghist[i]) : 0;
    }
    __syncthreads();
    const std::int32_t need = Pass == 0 ? a.top_k : st->remaining;
    constexpr int kPer      = kRadixBins / kSplitTopkThreads;
    int local               = 0;
    for (int k = 0; k < kPer; ++k) { local += hist[kRadixBins - 1 - (tid * kPer + k)]; }
    using Scan = cub::BlockScan<int, kSplitTopkThreads>;
    __shared__ typename Scan::TempStorage scan;
    int before = 0;
    Scan(scan).ExclusiveSum(local, before);
    for (int k = 0; k < kPer; ++k) {
        const int bin = kRadixBins - 1 - (tid * kPer + k);
        const int cnt = hist[bin];
        if (before < need && need <= before + cnt) {
            st->prefix    = prefix | (static_cast<std::uint32_t>(bin) << kShift);
            st->remaining = need - before;
        }
        before += cnt;
    }
    __syncthreads();
    for (int i = tid; i < kRadixBins; i += kSplitTopkThreads) { ghist[i] = 0; }
    if (tid == 0) { st->counter = 0; }
}

__global__ void __launch_bounds__(kSplitTopkThreads)
    dsa_topk_split_count_kernel(SelectArgs a, TopkSplitScratch s, std::int32_t chunk) {
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    const SplitColumn sc = split_column(a);
    if (!sc.split) { return; }
    const int tid           = static_cast<int>(threadIdx.x);
    const std::uint32_t thr = s.state[sc.slot].prefix;
    const float* row        = a.scores + static_cast<std::int64_t>(sc.slot) * a.row_stride;
    std::int32_t begin = 0, end = 0;
    split_range(sc.col.visible, chunk, begin, end);
    int greater = 0, equal = 0;
    for (std::int32_t b = begin + tid; b < end; b += kSplitTopkThreads) {
        const std::uint32_t key = order_key(row[b]);
        greater += key > thr;
        equal += key == thr;
    }
    using Reduce = cub::BlockReduce<int, kSplitTopkThreads>;
    __shared__ typename Reduce::TempStorage red;
    const int g_sum = Reduce(red).Sum(greater);
    __syncthreads();
    const int e_sum = Reduce(red).Sum(equal);
    if (tid == 0) {
        int* out =
            s.counts + (static_cast<std::int64_t>(sc.slot) * kMaxTopkSplits + blockIdx.x) * 2;
        out[0] = g_sum;
        out[1] = e_sum;
    }
}

__global__ void __launch_bounds__(kSplitTopkThreads)
    dsa_topk_split_emit_kernel(SelectArgs a, TopkSplitScratch s, std::int32_t chunk) {
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    const SplitColumn sc = split_column(a);
    if (!sc.split) { return; }
    const int tid           = static_cast<int>(threadIdx.x);
    std::int32_t* selected  = a.selected + static_cast<std::int64_t>(sc.col.column) * a.top_k;
    const std::uint32_t thr = s.state[sc.slot].prefix;
    const int ties          = s.state[sc.slot].remaining;
    const float* row        = a.scores + static_cast<std::int64_t>(sc.slot) * a.row_stride;
    __shared__ int cta_greater, cta_equal;
    if (tid == 0) {
        int gb = 0, eb = 0;
        const int* c = s.counts + static_cast<std::int64_t>(sc.slot) * kMaxTopkSplits * 2;
        for (unsigned k = 0; k < blockIdx.x; ++k) {
            gb += c[2 * k];
            eb += c[2 * k + 1];
        }
        cta_greater = gb;
        cta_equal   = eb;
    }
    std::int32_t cbegin = 0, cend = 0;
    split_range(sc.col.visible, chunk, cbegin, cend);
    const std::int32_t len   = cend - cbegin;
    const std::int32_t per   = (len + kSplitTopkThreads - 1) / kSplitTopkThreads;
    const std::int32_t begin = min(cend, cbegin + tid * per);
    const std::int32_t end   = min(cend, begin + per);
    int greater = 0, equal = 0;
    for (std::int32_t b = begin; b < end; ++b) {
        const std::uint32_t key = order_key(row[b]);
        greater += key > thr;
        equal += key == thr;
    }
    using Scan = cub::BlockScan<int, kSplitTopkThreads>;
    __shared__ typename Scan::TempStorage scan;
    int greater_before = 0, equal_before = 0;
    Scan(scan).ExclusiveSum(greater, greater_before);
    __syncthreads();
    Scan(scan).ExclusiveSum(equal, equal_before);
    __syncthreads();
    greater_before += cta_greater;
    equal_before += cta_equal;
    int taken_ties = max(0, min(equal, ties - equal_before));
    int out        = greater_before + min(equal_before, ties);
    for (std::int32_t b = begin; b < end; ++b) {
        const std::uint32_t key = order_key(row[b]);
        bool take               = key > thr;
        if (!take && key == thr && taken_ties > 0) {
            take = true;
            --taken_ties;
        }
        if (take) { selected[out++] = b; }
    }
    if (blockIdx.x == 0 && tid == 0) { a.counts[sc.col.column] = a.top_k; }
}

// ---------------------------------------------------------------------------------------------
// Filtered top-k of the long rows of a wide pass. The radix selection reads a row five times and
// counts every key; with 500k visible keys nearly all of them are far below the cut. So:
//   1. sample: a radix selection over ~8-16k sampled scores of the row gives a threshold, the score
//      of one of them, that about 1.1-1.7 times top_k of the keys are expected to reach;
//   2. filter: one read of the row, two bits per key (score >= and > threshold);
//   3. pick: the exact radix selection over the keys that reach it, in ascending key order.
// The result is dsa_topk_kernel's: when at least top_k keys reach the threshold, every key of the
// top k (and every key tied with the last one) does.
// More keys reach it than the pick stages when many share its score, as when no head weight of a
// column is positive and every key without a match scores 0. Then either top_k keys lie above it
// and the pick runs over those, or the threshold is the cut and the bits alone give the selection.
// Any other row (fewer than top_k keys reach the threshold) is marked and dsa_topk_kernel selects
// it from the whole row.

constexpr int kFilterThreads           = 256;
constexpr int kFilterKeys              = 8192; // keys per filter CTA
constexpr int kFilterMaxSamples        = 16384;
constexpr int kFilterMaxPicked         = 8192; // staged twice: order key and index
constexpr std::size_t kPickWords       = kFilterMaxPicked + kFilterMaxPicked / 32;
constexpr std::size_t kPickSharedBytes = sizeof(SelectShared) + 2 * kPickWords * 4 + 16;

struct FilterScratch {
    std::uint32_t* threshold; // [slots], order keys
    std::uint32_t* failed;    // [slots]
    std::uint32_t* reached;   // [slots][row_words], score >= threshold
    std::uint32_t* above;     // [slots][row_words], score > threshold
    std::int64_t row_words;
};

std::size_t filter_scratch_bytes(std::int32_t slots, std::int64_t row_stride) {
    return static_cast<std::size_t>(slots) * (2 + 2 * static_cast<std::size_t>(row_stride / 32)) *
           4;
}

FilterScratch filter_scratch(void* base, std::int32_t slots, std::int64_t row_stride) {
    FilterScratch f{};
    f.threshold = static_cast<std::uint32_t*>(base);
    f.failed    = f.threshold + slots;
    f.row_words = row_stride / 32;
    f.reached   = f.failed + slots;
    f.above     = f.reached + slots * f.row_words;
    return f;
}

__device__ __forceinline__ bool filter_row(const SelectArgs& a, const SlotColumn& col) {
    return col.exists && col.visible > a.split_min_keys && col.visible > a.top_k;
}

// One CTA per pass slot.
__global__ void __launch_bounds__(kSelectThreads)
    dsa_filter_sample_kernel(SelectArgs a, FilterScratch f) {
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    extern __shared__ __align__(16) std::uint8_t raw_shared[];
    SelectShared& sh        = *reinterpret_cast<SelectShared*>(raw_shared);
    auto* staged            = reinterpret_cast<std::uint32_t*>(raw_shared + sizeof(SelectShared));
    const int tid           = static_cast<int>(threadIdx.x);
    const std::int32_t slot = static_cast<std::int32_t>(blockIdx.x);
    const SlotColumn col    = slot_column(a, slot);
    if (!filter_row(a, col)) { return; }
    const float* row = a.scores + static_cast<std::int64_t>(slot) * a.row_stride;
    int shift        = 0;
    while ((col.visible >> shift) > kFilterMaxSamples) { ++shift; }
    const std::int32_t samples = col.visible >> shift;
    for (std::int32_t i = tid; i < samples; i += kSelectThreads) {
        // One key of each run of 2^shift, at a scattered place.
        const std::uint32_t jitter = (static_cast<std::uint32_t>(i) * 0x9E3779B1U) >> 16;
        staged[staged_index(i)] =
            order_key(row[(i << shift) + static_cast<std::int32_t>(jitter & ((1U << shift) - 1U))]);
    }
    if (tid == 0) {
        // Rank of the cut among the samples, plus four standard deviations.
        const float rank = static_cast<float>(a.top_k) * static_cast<float>(samples) /
                           static_cast<float>(col.visible);
        sh.prefix    = 0;
        sh.remaining = min(samples, static_cast<int>(rank + 4.0F * sqrtf(rank)) + 4);
    }
    __syncthreads();
    radix_pass(sh, staged, row, true, samples, 21, 11, 0u);
    radix_pass(sh, staged, row, true, samples, 10, 11, 0xFFE00000u);
    radix_pass(sh, staged, row, true, samples, 0, 10, 0xFFFFFC00u);
    if (tid == 0) { f.threshold[slot] = sh.prefix; }
}

// kFilterKeys keys of one slot per CTA.
__global__ void __launch_bounds__(kFilterThreads) dsa_filter_kernel(SelectArgs a, FilterScratch f) {
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    const std::int32_t slot = static_cast<std::int32_t>(blockIdx.y);
    const SlotColumn col    = slot_column(a, slot);
    if (!filter_row(a, col)) { return; }
    const float* row              = a.scores + static_cast<std::int64_t>(slot) * a.row_stride;
    const std::int64_t offset     = static_cast<std::int64_t>(slot) * f.row_words;
    std::uint32_t* reached        = f.reached + offset;
    std::uint32_t* above          = f.above + offset;
    const std::uint32_t threshold = f.threshold[slot];
    const int tid                 = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    constexpr int kWarps     = kFilterThreads / 32;
    const std::int32_t first = static_cast<std::int32_t>(blockIdx.x) * (kFilterKeys / 32);
    const std::int32_t words = (col.visible + 31) / 32;
    constexpr int kUnroll    = 4;
#pragma unroll 1
    for (int i = 0; i < kFilterKeys / 32 / kWarps; i += kUnroll) {
        std::uint32_t key[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const std::int32_t b = (first + warp + kWarps * (i + u)) * 32 + lane;
            key[u]               = b < col.visible ? order_key(row[b]) : 0U;
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const std::int32_t word = first + warp + kWarps * (i + u);
            if (word >= words) { break; }
            const bool live        = word * 32 + lane < col.visible;
            const std::uint32_t ge = __ballot_sync(0xFFFFFFFFU, live && key[u] >= threshold);
            const std::uint32_t gt = __ballot_sync(0xFFFFFFFFU, live && key[u] > threshold);
            if (lane == 0) {
                reached[word] = ge;
                above[word]   = gt;
            }
        }
    }
}

// One CTA per pass slot.
__global__ void __launch_bounds__(kSelectThreads)
    dsa_filter_pick_kernel(SelectArgs a, FilterScratch f) {
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    extern __shared__ __align__(16) std::uint8_t raw_shared[];
    SelectShared& sh = *reinterpret_cast<SelectShared*>(raw_shared);
    auto* staged     = reinterpret_cast<std::uint32_t*>(raw_shared + sizeof(SelectShared));
    std::uint32_t* const place  = staged + kPickWords; // the keys' indices
    std::uint32_t* const totals = place + kPickWords;  // keys reached, keys above
    const int tid               = static_cast<int>(threadIdx.x);
    const std::int32_t slot     = static_cast<std::int32_t>(blockIdx.x);
    const SlotColumn col        = slot_column(a, slot);
    if (!filter_row(a, col)) {
        if (tid == 0) { f.failed[slot] = 0; }
        return;
    }
    const float* row             = a.scores + static_cast<std::int64_t>(slot) * a.row_stride;
    std::int32_t* selected       = a.selected + static_cast<std::int64_t>(col.column) * a.top_k;
    const std::int64_t offset    = static_cast<std::int64_t>(slot) * f.row_words;
    const std::uint32_t* reached = f.reached + offset;
    const std::uint32_t* above   = f.above + offset;
    const std::int32_t words     = (col.visible + 31) / 32;
    const std::int32_t per       = (words + kSelectThreads - 1) / kSelectThreads;
    const std::int32_t begin     = min(words, tid * per);
    const std::int32_t end       = min(words, begin + per);
    // The keys of this thread's words, those before them, and all of them in totals[at].
    const auto count_bits = [&](const std::uint32_t* bits, int at) {
        int count = 0, before = 0;
        for (std::int32_t w = begin; w < end; ++w) { count += __popc(bits[w]); }
        SelectShared::Scan(sh.scan).ExclusiveSum(count, before);
        if (tid == kSelectThreads - 1) { totals[at] = static_cast<std::uint32_t>(before + count); }
        __syncthreads();
        return before;
    };
    const std::uint32_t* bits = reached;
    int before                = count_bits(reached, 0);
    auto picked               = static_cast<std::int32_t>(totals[0]);
    if (picked > kFilterMaxPicked) {
        const int above_before        = count_bits(above, 1);
        const auto keys_above         = static_cast<std::int32_t>(totals[1]);
        const std::int32_t from_equal = a.top_k - keys_above;
        if (from_equal > 0) {
            // The threshold is the cut: every key above it and the first ones equal to it.
            const int equal_before = before - above_before;
            int out                = above_before + min(equal_before, from_equal);
            int ties               = max(0, from_equal - equal_before);
            for (std::int32_t w = begin; w < end; ++w) {
                const std::uint32_t over = above[w];
                for (std::uint32_t m = ties > 0 ? reached[w] : over; m != 0; m &= m - 1U) {
                    const std::uint32_t bit = m & (0U - m);
                    if ((over & bit) == 0) {
                        if (ties == 0) { continue; }
                        --ties;
                    }
                    selected[out++] = w * 32 + __ffs(m) - 1;
                }
            }
            if (tid == 0) {
                a.counts[col.column] = a.top_k;
                f.failed[slot]       = 0;
            }
            return;
        }
        bits   = above;
        before = above_before;
        picked = keys_above;
    }
    const bool failed = picked < a.top_k || picked > kFilterMaxPicked;
    if (tid == 0) { f.failed[slot] = failed ? 1U : 0U; }
    if (failed) { return; }
    for (std::int32_t w = begin; w < end; ++w) {
        for (std::uint32_t m = bits[w]; m != 0; m &= m - 1U) {
            place[staged_index(before++)] = static_cast<std::uint32_t>(w * 32 + __ffs(m) - 1);
        }
    }
    if (tid == 0) {
        sh.prefix    = 0;
        sh.remaining = a.top_k;
    }
    __syncthreads();
    for (std::int32_t i = tid; i < picked; i += kSelectThreads) {
        staged[staged_index(i)] = order_key(row[place[staged_index(i)]]);
    }
    __syncthreads();
    radix_pass(sh, staged, row, true, picked, 21, 11, 0u);
    radix_pass(sh, staged, row, true, picked, 10, 11, 0xFFE00000u);
    radix_pass(sh, staged, row, true, picked, 0, 10, 0xFFFFFC00u);
    const std::uint32_t cut  = sh.prefix;
    const int ties           = sh.remaining;
    const std::int32_t share = (picked + kSelectThreads - 1) / kSelectThreads;
    const std::int32_t lo    = min(picked, tid * share);
    const std::int32_t hi    = min(picked, lo + share);
    int greater = 0, equal = 0;
    for (std::int32_t i = lo; i < hi; ++i) {
        greater += staged[staged_index(i)] > cut;
        equal += staged[staged_index(i)] == cut;
    }
    int greater_before = 0, equal_before = 0;
    SelectShared::Scan(sh.scan).ExclusiveSum(greater, greater_before);
    __syncthreads();
    SelectShared::Scan(sh.scan).ExclusiveSum(equal, equal_before);
    int taken_ties = max(0, min(equal, ties - equal_before));
    int out        = greater_before + min(equal_before, ties);
    for (std::int32_t i = lo; i < hi; ++i) {
        const std::uint32_t key = staged[staged_index(i)];
        bool take               = key > cut;
        if (!take && key == cut && taken_ties > 0) {
            take = true;
            --taken_ties;
        }
        if (take) { selected[out++] = static_cast<std::int32_t>(place[staged_index(i)]); }
    }
    if (tid == 0) { a.counts[col.column] = a.top_k; }
}

__global__ void dsa_zero_kernel(std::uint32_t* words, std::int64_t count) {
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        words[i] = 0;
    }
}

std::int64_t round_up(std::int64_t x, std::int64_t m) { return (x + m - 1) / m * m; }

} // namespace

DsaSelectPlan dsa_select_plan(std::uint32_t max_visible_keys, std::int32_t width,
                              std::int32_t lanes, std::int32_t top_k) {
    DsaSelectPlan p{};
    p.tile_columns   = width >= 16 ? 16 : (width >= 3 ? 4 : width);
    p.tiles_per_lane = (width + p.tile_columns - 1) / p.tile_columns;
    p.total_tiles    = p.tiles_per_lane * lanes;
    p.row_stride     = round_up(static_cast<std::int64_t>(max_visible_keys), kChunkKeys);
    p.score          = max_visible_keys > static_cast<std::uint32_t>(top_k);
    const std::size_t tile_bytes =
        static_cast<std::size_t>(p.tile_columns) * static_cast<std::size_t>(p.row_stride) * 4;
    p.pass_tiles = p.score ? static_cast<std::int32_t>(std::clamp<std::size_t>(
                                 kPassScoreBytes / tile_bytes, 1, p.total_tiles))
                           : p.total_tiles;
    const bool long_rows =
        p.score && max_visible_keys > static_cast<std::uint32_t>(kSplitTopkMinKeys);
    p.filter = long_rows && p.tile_columns == 16;
    // Wide score CTAs only for the filter's rows, and only where a pass still has enough of them to
    // fill the GPU.
    const auto wide_ctas = (p.row_stride + kWideChunkKeys - 1) / kWideChunkKeys * p.pass_tiles;
    p.chunk_keys         = p.filter && wide_ctas >= kWideChunkCtas ? kWideChunkKeys : kChunkKeys;
    p.chunks = static_cast<std::int32_t>((p.row_stride + p.chunk_keys - 1) / p.chunk_keys);
    const std::int32_t slots = p.pass_tiles * p.tile_columns;
    p.split                  = long_rows && !p.filter && slots <= kSplitTopkMaxSlots;
    if (p.split) {
        const std::int64_t keys = max_visible_keys;
        p.splits                = static_cast<std::int32_t>(
            std::min<std::int64_t>(kMaxTopkSplits, (keys + kSplitTopkKeys - 1) / kSplitTopkKeys));
        p.split_chunk = static_cast<std::int32_t>((keys + p.splits - 1) / p.splits);
    }
    return p;
}

std::size_t dsa_select_scratch_bytes(const DsaSelectPlan& p) {
    if (!p.score) { return 0; }
    const std::int32_t slots = p.pass_tiles * p.tile_columns;
    const std::size_t scores =
        static_cast<std::size_t>(slots) * static_cast<std::size_t>(p.row_stride) * 4;
    return scores + (p.split ? 256 + topk_split_scratch_bytes(slots) : 0) +
           (p.filter ? 256 + filter_scratch_bytes(slots, p.row_stride) : 0);
}

std::uint32_t dsa_select_longer_pass_keys(const DsaSelectPlan& p) {
    if (!p.score || p.pass_tiles == p.total_tiles) { return 0; }
    const std::size_t tile_bytes = kPassScoreBytes / static_cast<std::size_t>(p.pass_tiles + 1);
    return static_cast<std::uint32_t>(tile_bytes / 4 / static_cast<std::size_t>(p.tile_columns) /
                                      kChunkKeys * kChunkKeys);
}

void dsa_select_launch(const Tensor& index_query, const Tensor& head_weights,
                       const Tensor& cache_positions, const Tensor& valid_columns,
                       const Tensor& table_rows, const DsaKvLayerView& kv, std::int32_t top_k,
                       const DsaSelectPlan& plan, void* scratch, Tensor& selected, Tensor& counts,
                       cudaStream_t stream) {
    SelectArgs a{};
    a.index_query     = static_cast<const std::uint16_t*>(index_query.data);
    a.head_weights    = static_cast<const std::uint16_t*>(head_weights.data);
    a.cache_positions = static_cast<const std::int32_t*>(cache_positions.data);
    a.valid_columns   = static_cast<const std::int32_t*>(valid_columns.data);
    a.table_rows      = static_cast<const std::int32_t*>(table_rows.data);
    a.block_tables    = static_cast<const std::int32_t*>(kv.block_tables.data);
    a.index_codes     = static_cast<const std::uint8_t*>(kv.index_codes.data);
    a.index_scales    = static_cast<const float*>(kv.index_scales.data);
    a.scores          = static_cast<float*>(scratch);
    a.selected        = static_cast<std::int32_t*>(selected.data);
    a.counts          = static_cast<std::int32_t*>(counts.data);
    a.row_stride      = plan.row_stride;
    a.table_stride    = kv.block_tables.ne[0];
    a.width           = cache_positions.ne[0];
    a.lanes           = cache_positions.ne[1];
    a.tile_columns    = plan.tile_columns;
    a.tiles_per_lane  = plan.tiles_per_lane;
    a.top_k           = top_k;
    a.split_min_keys  = plan.split || plan.filter ? kSplitTopkMinKeys : 0;

    const std::int32_t slots = plan.pass_tiles * plan.tile_columns;
    TopkSplitScratch split{};
    FilterScratch filter{};
    if (plan.split || plan.filter) {
        const std::size_t score_bytes =
            static_cast<std::size_t>(slots) * static_cast<std::size_t>(plan.row_stride) * 4;
        void* tail = static_cast<std::uint8_t*>(scratch) + round_up(score_bytes, 256);
        if (plan.split) {
            split = topk_split_scratch(tail, slots);
        } else {
            filter          = filter_scratch(tail, slots, plan.row_stride);
            a.filter_failed = filter.failed;
        }
    }
    // Kernel attributes are per device: both tensor-parallel ranks launch this kernel.
    static FuncAttrPerDevice topk_attribute;
    topk_attribute.ensure(dsa_topk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                          static_cast<int>(kTopkSharedBytes));
    static FuncAttrPerDevice sample_attribute;
    sample_attribute.ensure(dsa_filter_sample_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            static_cast<int>(kTopkSharedBytes));
    static FuncAttrPerDevice pick_attribute;
    pick_attribute.ensure(dsa_filter_pick_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                          static_cast<int>(kPickSharedBytes));

    for (std::int32_t begin = 0; begin < plan.total_tiles; begin += plan.pass_tiles) {
        a.tile_begin             = begin;
        const std::int32_t tiles = std::min(plan.pass_tiles, plan.total_tiles - begin);
        if (plan.score) {
            const dim3 grid(static_cast<unsigned>(plan.chunks), static_cast<unsigned>(tiles));
            if (plan.chunk_keys == kWideChunkKeys) {
                CUDA_CHECK(pdl::launch_dependent({grid, dim3(kScoreThreads), 0, stream},
                                                 dsa_score_kernel<4, 2, kWideChunkKeys>, a));
            } else if (plan.tile_columns == 16) {
                CUDA_CHECK(pdl::launch_dependent({grid, dim3(kScoreThreads), 0, stream},
                                                 dsa_score_kernel<4, 2, kChunkKeys>, a));
            } else {
                CUDA_CHECK(pdl::launch_dependent({grid, dim3(kScoreThreads), 0, stream},
                                                 dsa_score_kernel<1, 8, kChunkKeys>, a));
            }
        }
        const auto pass_slots = static_cast<unsigned>(tiles * plan.tile_columns);
        if (plan.filter) {
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(pass_slots), dim3(kSelectThreads), kTopkSharedBytes, stream},
                dsa_filter_sample_kernel, a, filter));
            const auto parts =
                static_cast<unsigned>((plan.row_stride + kFilterKeys - 1) / kFilterKeys);
            CUDA_CHECK(
                pdl::launch_dependent({dim3(parts, pass_slots), dim3(kFilterThreads), 0, stream},
                                      dsa_filter_kernel, a, filter));
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(pass_slots), dim3(kSelectThreads), kPickSharedBytes, stream},
                dsa_filter_pick_kernel, a, filter));
        }
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(pass_slots), dim3(kSelectThreads), kTopkSharedBytes, stream}, dsa_topk_kernel,
            a));
        if (plan.split) {
            const std::int64_t words =
                static_cast<std::int64_t>(topk_split_scratch_bytes(slots)) / 4;
            CUDA_CHECK(pdl::launch_dependent({dim3(64), dim3(256), 0, stream}, dsa_zero_kernel,
                                             reinterpret_cast<std::uint32_t*>(split.hist), words));
            const dim3 grid(static_cast<unsigned>(plan.splits), pass_slots);
            CUDA_CHECK(pdl::launch_dependent({grid, dim3(kSplitTopkThreads), 0, stream},
                                             dsa_topk_split_hist_kernel<0>, a, split,
                                             plan.split_chunk));
            CUDA_CHECK(pdl::launch_dependent({grid, dim3(kSplitTopkThreads), 0, stream},
                                             dsa_topk_split_hist_kernel<1>, a, split,
                                             plan.split_chunk));
            CUDA_CHECK(pdl::launch_dependent({grid, dim3(kSplitTopkThreads), 0, stream},
                                             dsa_topk_split_hist_kernel<2>, a, split,
                                             plan.split_chunk));
            CUDA_CHECK(pdl::launch_dependent({grid, dim3(kSplitTopkThreads), 0, stream},
                                             dsa_topk_split_count_kernel, a, split,
                                             plan.split_chunk));
            CUDA_CHECK(pdl::launch_dependent({grid, dim3(kSplitTopkThreads), 0, stream},
                                             dsa_topk_split_emit_kernel, a, split,
                                             plan.split_chunk));
        }
    }
}

} // namespace ninfer::ops::detail
