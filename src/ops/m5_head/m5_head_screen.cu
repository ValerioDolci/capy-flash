// ninfer::ops - the leading logits of the Mistral 5 output head (m5_head_screen.h).
#include "ninfer/ops/m5_head_screen.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/split_bf16.cuh"
#include "ops/common/validate.h"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int K               = 3072;
constexpr float kInf          = INFINITY;
constexpr int kTileRows       = kHeadScreenTile;
constexpr int kGroups         = 64;
constexpr int kPhases         = 6; // warps that share a tile's high plane
constexpr int kScanWarps      = kPhases + 1;
constexpr int kScanThreads    = kScanWarps * kWarpSize;
constexpr int kCandidates     = 2 * kHeadScreenTiles; // tiles of one vote, ties included
constexpr int kVoteThreads    = 1024;
constexpr int kSelectThreads  = 256;
constexpr int kEight          = 8; // columns of one product and of one pass over the kept rows
constexpr float kNormRounding = 0x1p-13F;

// A peer's rows as a list: `count` rows, then per row its columns; or, with count above the list's
// capacity, every row of the first column, then of the next.
struct Exchange {
    std::int32_t count;
    std::int32_t pad[3];
    std::int32_t rows[kHeadScreenListRows];
};

// The cuts [T], the row counter, the list [kHeadScreenListRows], the bounds [T][rows] and the
// tiles' largest [T][rows / 16].
struct Workspace {
    float* cuts;
    std::int32_t* count;
    std::int32_t* rows;
    float* bounds;
    float* tile_max;
};

std::size_t list_rows(std::int32_t rows) { return std::min(rows, kHeadScreenListRows); }

Workspace workspace_of(void* p, std::int32_t rows, std::int32_t columns) {
    auto* floats = static_cast<float*>(p);
    Workspace w{};
    w.cuts     = floats;
    w.count    = reinterpret_cast<std::int32_t*>(floats + kHeadScreenColumns);
    w.rows     = w.count + kHeadScreenColumns;
    w.bounds   = floats + 2 * kHeadScreenColumns + list_rows(rows);
    w.tile_max = w.bounds + static_cast<std::size_t>(rows) * columns;
    return w;
}

void require(bool condition, const char* op, const std::string& message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

bool is_dense(const Tensor& t, DType dtype) {
    return t.dtype == dtype && t.data != nullptr && t.is_contiguous() && t.numel() > 0;
}

int device_sms() {
    int device = 0, sms = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    return sms;
}

dim3 grid_of(std::int64_t items, std::int64_t per_block, int cap) {
    return dim3(static_cast<unsigned>(
        std::clamp<std::int64_t>((items + per_block - 1) / per_block, 1, cap)));
}

template <class Kernel>
void allow_shared(Kernel* kernel, std::size_t bytes) {
    if (bytes > 40U * 1024U) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(bytes)));
    }
}

__device__ __forceinline__ bool scores_every(const std::int32_t* every) {
    return every != nullptr && *every != 0;
}

__device__ __forceinline__ uint4 stream_load(const std::uint8_t* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ unsigned word_of(const uint4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// The high plane's estimate of a weight over its row's scale: the byte's sign, code and mantissa
// with the low half byte at 8. Bytes 0 and 2 of `bytes` as a pair of BF16.
__device__ __forceinline__ unsigned estimate_pair(unsigned bytes) {
    return (bytes << 8 & 0x80008000U) | (bytes << 4 & 0x07F007F0U) | 0x38083808U;
}

// ---- Load-time build ----------------------------------------------------------------------------

// One row a block, a thread per group.
__global__ void build_kernel(SplitBf16 weight, std::uint8_t* __restrict__ codes,
                             float2* __restrict__ scales) {
    __shared__ float norms[kGroups];
    const int group = threadIdx.x;
    for (int v = blockIdx.x; v < weight.n; v += gridDim.x) {
        const std::size_t at      = static_cast<std::size_t>(v) * weight.k;
        const SplitBf16Row record = weight.rows[v];
        double error = 0, exact = 0, estimate = 0;
        for (int p = group; p < weight.k; p += kGroups) {
            const std::size_t eight = at + p / 8 * 8;
            split_bf16::LaneBytes<8> bytes;
            split_bf16::load_lane(weight.high + eight, weight.low + eight / 2, bytes);
            float weights[8];
            split_bf16::decode(bytes, weights);
            split_bf16::for_escapes(bytes, weight.exceptions + record.exceptions, p / 8 * 8,
                                    [&](int j, unsigned word) {
                                        weights[j] = __uint_as_float(word << 16) / record.scale;
                                    });
            const double w = weights[p % 8];
            const double e =
                __uint_as_float(estimate_pair(bytes.high[p % 8 / 4] >> 8 * (p % 4) & 0xFFU) << 16);
            error += (w - e) * (w - e);
            exact += w * w;
            estimate += e * e;
        }
        // A hair above what is due, for the roundings of the code, the step and its products.
        norms[group] = static_cast<float>(
            (sqrt(error) + kNormRounding * (sqrt(exact) + sqrt(estimate))) * (1.0 + 0x1p-10));
        __syncthreads();
        float largest = 0;
        bool finite   = true;
        for (int g = 0; g < kGroups; ++g) {
            largest = fmaxf(largest, norms[g]);
            finite  = finite && isfinite(norms[g]);
        }
        const float step = largest / 255.0F * (1.0F + 0x1p-20F);
        // Always scored: a row with an infinite or NaN weight, and one of weights so small that its
        // step loses bits.
        const bool bounded = finite && record.scale * step >= 0x1p-100F;
        codes[static_cast<std::size_t>(v) * kGroups + group] =
            bounded ? static_cast<std::uint8_t>(fminf(ceilf(norms[group] / step), 255.0F)) : 255;
        if (group == 0) {
            scales[v] = make_float2(record.scale, bounded ? record.scale * step : kInf);
        }
        __syncthreads();
    }
}

// ---- Bounds -------------------------------------------------------------------------------------

// The part of the positions that one launch multiplies with up to 8 N columns: 1 / N of them. The
// columns' values take 6 / N KiB of shared memory each: two blocks fit an SM up to 7 columns in one
// part and up to 13 in two.
template <int N>
struct ScanPart {
    // Chunks of 64 positions, 16 to each of 4 lanes.
    static constexpr int kPerWarp = K / 64 / kPhases / N;
    static constexpr int kChunks  = kPhases * kPerWarp;
    static_assert(kChunks * 64 * N == K);
    static constexpr int kColumn = kChunks * 16; // a column's groups of 4 positions

    static constexpr std::size_t shared(int columns) { return columns * kColumn * sizeof(uint2); }
};

// The bounds of a tile of 16 rows per step on the tensor cores, up to 8 N columns: 6 warps a sixth
// of the part's high plane each, one the norms. The parts run one after the other, the sums so far
// in `bounds`; the last one makes the bounds of them.
template <int N>
__global__ void __launch_bounds__(kScanThreads, N > 2 ? 1 : 2)
    bound_kernel(SplitBf16 weight, const std::uint8_t* __restrict__ norms,
                 const float2* __restrict__ scales, const std::uint16_t* __restrict__ x,
                 int columns, int part, float* __restrict__ bounds, float* __restrict__ tile_max,
                 const std::int32_t* __restrict__ every) {
    if (scores_every(every)) { return; }
    using Part            = ScanPart<N>;
    constexpr int kChunks = Part::kPerWarp;
    const bool last       = part == N - 1;
    // The columns' values [columns][Part::kChunks][4][4]: [i][t] holds positions 4 i .. 4 i + 3 of
    // the 16 of lane t, the even ones first.
    extern __shared__ uint2 values[];
    // BF16, in the same order, read four at a time.
    __shared__ __align__(8) std::uint16_t xnorm[kEight * N][kGroups];
    __shared__ float sums[kScanWarps][kTileRows][kEight * N];
    __shared__ float2 scale[kTileRows];
    const int tid = threadIdx.x, lane = tid % kWarpSize, warp = tid / kWarpSize;
    const int g = lane / 4, t = lane % 4;
    // Positions p .. p + 3 of a column, p a multiple of 4: consecutive weights.
    const auto four_of = [&](int column, int p) {
        return *reinterpret_cast<const uint2*>(x + static_cast<std::size_t>(column) * K +
                                               split_bf16::weight_index(p, K));
    };
    for (int i = tid; i < columns * Part::kColumn; i += kScanThreads) {
        const int at  = part * Part::kColumn + i % Part::kColumn;
        const uint2 v = four_of(i / Part::kColumn, at / 16 * 64 + at % 4 * 16 + at / 4 % 4 * 4);
        values[i]     = make_uint2((v.x & 0xFFFFU) | v.y << 16, v.x >> 16 | (v.y & 0xFFFF0000U));
    }
    // ||x_g|| rounded up; the added 2^-60 stands for squares and products that vanish.
    for (int i = tid; last && i < kEight * N * kGroups / 4; i += kScanThreads) {
        const int column = i / (kGroups / 4), first = i % (kGroups / 4) * 4;
        float squares[4] = {};
        for (int p = first; column < columns && p < K; p += kGroups) {
            const uint2 v          = four_of(column, p);
            const unsigned four[4] = {v.x << 16, v.x & 0xFFFF0000U, v.y << 16, v.y & 0xFFFF0000U};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float f = __uint_as_float(four[j]);
                squares[j]    = fmaf(f, f, squares[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float norm = sqrtf(squares[j]) * (1.0F + 0x1p-20F) + 0x1p-60F;
            // NaN counts as infinity: the rounding would carry its pattern into the sign.
            const unsigned bits = __float_as_uint(norm < kInf ? norm : kInf);
            xnorm[column][first + j / 2 + j % 2 * 2] =
                static_cast<std::uint16_t>((bits + 0xFFFFU) >> 16);
        }
    }
    __syncthreads();
    const int tiles = weight.n / kTileRows;
    for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const std::size_t row = static_cast<std::size_t>(tile) * kTileRows + g;
        float acc[N][4]       = {};
        const auto multiply   = [&](unsigned a0, unsigned a1, unsigned a2, unsigned a3, int n,
                                  const uint2& b) {
            mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], a0, a1, a2, a3, b.x, b.y);
        };
        if (warp < kPhases) {
            // A lane's column of each product; past the last one, again the last: nobody reads it.
            const uint2* fragments[N];
#pragma unroll
            for (int n = 0; n < N; ++n) {
                fragments[n] = values + min(kEight * n + g, columns - 1) * Part::kColumn +
                               warp * kChunks * 16 + t;
            }
            const std::uint8_t* at =
                weight.high + row * K + 64 * (part * Part::kChunks + warp * kChunks) + 16 * t;
            uint4 upper[kChunks], lower[kChunks];
#pragma unroll
            for (int c = 0; c < kChunks; ++c) {
                upper[c] = stream_load(at + 64 * c);
                lower[c] = stream_load(at + 64 * c + 8 * K);
            }
#pragma unroll
            for (int c = 0; c < kChunks; ++c) {
#pragma unroll
                for (int four = 0; four < 4; ++four) {
                    const unsigned u = word_of(upper[c], four), l = word_of(lower[c], four);
                    const unsigned a0 = estimate_pair(u), a2 = estimate_pair(u >> 8);
                    const unsigned a1 = estimate_pair(l), a3 = estimate_pair(l >> 8);
#pragma unroll
                    for (int n = 0; n < N; ++n) {
                        multiply(a0, a1, a2, a3, n, fragments[n][16 * c + 4 * four]);
                    }
                }
            }
        } else if (last) {
            const std::uint8_t* at = norms + row * kGroups + 16 * t;
            const uint4 upper      = *reinterpret_cast<const uint4*>(at);
            const uint4 lower      = *reinterpret_cast<const uint4*>(at + 8 * kGroups);
            if (lane < kTileRows) {
                scale[lane] = scales[static_cast<std::size_t>(tile) * kTileRows + lane];
            }
            // Integers up to 255 are BF16 numbers.
            const auto pair = [](unsigned bytes) {
                return __float_as_uint(static_cast<float>(bytes & 0xFFU)) >> 16 |
                       __float_as_uint(static_cast<float>(bytes >> 16 & 0xFFU));
            };
#pragma unroll
            for (int four = 0; four < 4; ++four) {
                const unsigned u = word_of(upper, four), l = word_of(lower, four);
                const unsigned a0 = pair(u), a2 = pair(u >> 8), a1 = pair(l), a3 = pair(l >> 8);
#pragma unroll
                for (int n = 0; n < N; ++n) {
                    multiply(
                        a0, a1, a2, a3, n,
                        *reinterpret_cast<const uint2*>(&xnorm[kEight * n + g][16 * t + 4 * four]));
                }
            }
        }
#pragma unroll
        for (int n = 0; n < N; ++n) {
            sums[warp][g][kEight * n + 2 * t]                     = acc[n][0];
            sums[warp][g][kEight * n + 2 * t + 1]                 = acc[n][1];
            sums[warp][g + kTileRows / 2][kEight * n + 2 * t]     = acc[n][2];
            sums[warp][g + kTileRows / 2][kEight * n + 2 * t + 1] = acc[n][3];
        }
        __syncthreads();
        const int r = tid % kTileRows;
        for (int column = tid / kTileRows; column < columns; column += kScanThreads / kTileRows) {
            float* const to = bounds + static_cast<std::size_t>(column) * weight.n +
                              static_cast<std::size_t>(tile) * kTileRows + r;
            float sum = part == 0 ? 0.0F : *to;
#pragma unroll
            for (int p = 0; p < kPhases; ++p) { sum += sums[p][r][column]; }
            if (!last) {
                *to = sum;
                continue;
            }
            const float2 by = scale[r];
            float bound     = fmaf(by.y, sums[kPhases][r][column], by.x * sum);
            if (isnan(bound)) { bound = kInf; }
            *to = bound;
            for (int offset = kTileRows / 2; offset > 0; offset >>= 1) {
                bound = fmaxf(bound, __shfl_xor_sync(0xFFFFU << (lane & 16), bound, offset));
            }
            if (r == 0) { tile_max[static_cast<std::size_t>(column) * tiles + tile] = bound; }
        }
        __syncthreads();
    }
}

// ---- Cuts ---------------------------------------------------------------------------------------

// The next smaller BF16 number of a finite one.
__device__ __forceinline__ float below(float bf16) {
    const unsigned bits = __float_as_uint(bf16) >> 16;
    if ((bits & 0x7FFFU) == 0U) { return __uint_as_float(0x80010000U); }
    return __uint_as_float((bits & 0x8000U) != 0U ? (bits + 1U) << 16 : (bits - 1U) << 16);
}

// One block a column: the kHeadScreenTiles tiles with the largest bounds, the exact logit of the
// first row of each, and the cut under the `leaders`-th best of them.
__global__ void __launch_bounds__(kVoteThreads)
    cut_kernel(SplitBf16 weight, const uint4* __restrict__ x, const float* __restrict__ bounds,
               const float* __restrict__ tile_max, HeadLeading leading, float* __restrict__ cuts,
               std::int32_t* __restrict__ count, const std::int32_t* __restrict__ every) {
    const int tid = threadIdx.x, column = blockIdx.x, lane = tid % kWarpSize;
    const int warp = tid / kWarpSize, tiles = weight.n / kTileRows;
    if (column == 0 && tid == 0) { *count = 0; }
    if (scores_every(every)) { return; }
    extern __shared__ float largest[]; // [tiles]
    __shared__ int counts[kVoteThreads / kWarpSize];
    __shared__ float extremes[kVoteThreads / kWarpSize][2];
    __shared__ int chosen[kCandidates];
    __shared__ float logits[kCandidates];
    __shared__ int found;
    float low = kInf, high = -kInf;
    for (int i = tid; i < tiles; i += kVoteThreads) {
        const float v = tile_max[static_cast<std::size_t>(column) * tiles + i];
        largest[i]    = v;
        low           = fminf(low, v);
        high          = fmaxf(high, v);
    }
    low  = -warp_max(-low);
    high = warp_max(high);
    if (tid == 0) { found = 0; }
    if (lane == 0) {
        extremes[warp][0] = low;
        extremes[warp][1] = high;
    }
    __syncthreads();
    for (int i = 0; i < kVoteThreads / kWarpSize; ++i) {
        low  = fminf(low, extremes[i][0]);
        high = fmaxf(high, extremes[i][1]);
    }
    // Bisection: at least kHeadScreenTiles tiles reach `low`.
    for (int step = 0; step < 16; ++step) {
        const float middle = 0.5F * low + 0.5F * high;
        int n              = 0;
        for (int i = tid; i < tiles; i += kVoteThreads) { n += largest[i] >= middle; }
        n = warp_sum(n);
        __syncthreads();
        if (lane == 0) { counts[warp] = n; }
        __syncthreads();
        n = 0;
        for (int i = 0; i < kVoteThreads / kWarpSize; ++i) { n += counts[i]; }
        (n >= kHeadScreenTiles ? low : high) = middle;
    }
    for (int i = tid; i < tiles; i += kVoteThreads) {
        if (largest[i] >= low) {
            const int slot = atomicAdd(&found, 1);
            if (slot < kCandidates) { chosen[slot] = i; }
        }
    }
    __syncthreads();
    // Any set of rows gives a valid cut; a better set, fewer rows above it.
    const int n             = min(found, kCandidates);
    const uint4* const x_of = x + static_cast<std::size_t>(column) * (K / 8);
    for (int slot = warp; slot < n; slot += kVoteThreads / kWarpSize) {
        const int first = chosen[slot] * kTileRows;
        const float b   = lane < kTileRows
                              ? bounds[static_cast<std::size_t>(column) * weight.n + first + lane]
                              : -kInf;
        const int row = first + __ffs(__ballot_sync(kFullWarpMask, b == largest[chosen[slot]])) - 1;
        float acc[1]  = {};
        const float by = weight.rows[row].scale;
        split_bf16::accumulate_row<K, 1>(weight, row, lane, x_of, acc);
        const float logit = warp_sum(acc[0]) * by;
        if (lane == 0) { logits[slot] = logit; }
    }
    __syncthreads();
    // Logits that a reader would skip do not count.
    const bool sampled  = leading == HeadLeading::Sampled;
    const auto rounded  = [](float v) { return __bfloat162float(__float2bfloat16_rn(v)); };
    const auto readable = [&](float v) { return isfinite(sampled ? rounded(v) : v); };
    if (tid == 0) { cuts[column] = -kInf; }
    __syncthreads();
    if (tid < n && readable(logits[tid])) {
        const float mine = logits[tid];
        int before       = 0;
        for (int i = 0; i < n; ++i) {
            const float v = logits[i];
            before += readable(v) && (v > mine || (v == mine && i < tid));
        }
        if (before == (sampled ? min(kHeadScreenSampled, weight.n) : 1) - 1) {
            // Sampled: what rounds to the BF16 value of `mine` or above it.
            const float value = rounded(mine);
            cuts[column]      = sampled ? 0.5F * value + 0.5F * below(value) : mine;
        }
    }
}

// ---- Rows ---------------------------------------------------------------------------------------

// Each warp tests 32 rows, a lane each, then scores the kept ones in columns [first, first + NC).
// Its rows are 4 runs of 8, a quarter of the head apart: the kept ones cluster (common tokens have
// low IDs). The launch of first = 0 lists them.
template <int NC>
__global__ void __launch_bounds__(kSelectThreads)
    select_kernel(SplitBf16 weight, const uint4* __restrict__ x, int columns, int first,
                  const float* __restrict__ cuts, const float* __restrict__ bounds,
                  float* __restrict__ out, std::int64_t stride, std::int32_t* __restrict__ count,
                  std::int32_t* __restrict__ listed, const std::int32_t* __restrict__ every) {
    extern __shared__ uint4 xs[]; // [NC][K / 8], zeros past the last column
    constexpr int kVectors = K / 8;
    const int lane = threadIdx.x % kWarpSize, rows = weight.n;
    const int scored = min(NC, columns - first);
    const bool all   = scores_every(every);
    for (int i = threadIdx.x; i < NC * kVectors; i += kSelectThreads) {
        xs[i] = i < scored * kVectors ? x[first * kVectors + i] : make_uint4(0U, 0U, 0U, 0U);
    }
    __syncthreads();
    float* const to   = out + first * stride;
    const int quarter = (rows + 31) / 32 * 8;
    const auto row_of = [&](int base, int l) { return base + l % 8 + l / 8 * quarter; };
    for (int base = (blockIdx.x * 8 + threadIdx.x / kWarpSize) * 8; base < quarter;
         base += gridDim.x * 64) {
        const int v = row_of(base, lane);
        bool keep   = false;
        if (v < rows) {
            keep = all;
            for (int c = 0; c < columns && !keep; ++c) {
                keep = !(bounds[static_cast<std::size_t>(c) * rows + v] < cuts[c]);
            }
            if (!keep) {
                for (int c = 0; c < scored; ++c) { to[c * stride + v] = -kInf; }
            }
        }
        unsigned mask = __ballot_sync(kFullWarpMask, keep);
        if (first == 0 && mask != 0U) {
            int slot = lane == 0 ? atomicAdd(count, __popc(mask)) : 0;
            slot     = __shfl_sync(kFullWarpMask, slot, 0) + __popc(mask & ((1U << lane) - 1U));
            if (keep && slot < kHeadScreenListRows) { listed[slot] = v; }
        }
        for (; mask != 0U; mask &= mask - 1) {
            const int row  = row_of(base, __ffs(mask) - 1);
            const float by = weight.rows[row].scale;
            float acc[NC]  = {};
            split_bf16::accumulate_row<K, NC>(weight, row, lane, xs, acc);
#pragma unroll
            for (int c = 0; c < NC; ++c) { acc[c] = warp_sum(acc[c]) * by; }
            if (lane >= scored) { continue; }
            float logit = acc[0];
#pragma unroll
            for (int c = 1; c < NC; ++c) {
                if (lane == c) { logit = acc[c]; }
            }
            to[lane * stride + row] = logit;
        }
    }
}

// ---- Peer exchange ------------------------------------------------------------------------------

__global__ void publish_kernel(const float* __restrict__ selected,
                               const std::int32_t* __restrict__ count,
                               const std::int32_t* __restrict__ listed,
                               Exchange* __restrict__ exchange, int rows, int columns) {
    auto* to             = reinterpret_cast<float*>(exchange + 1);
    const std::int32_t n = *count;
    const int id         = blockIdx.x * blockDim.x + threadIdx.x;
    const int step       = gridDim.x * blockDim.x;
    if (id == 0) { exchange->count = n; }
    if (n > kHeadScreenListRows) {
        for (std::int64_t i = id; i < static_cast<std::int64_t>(rows) * columns; i += step) {
            to[i] = selected[i];
        }
        return;
    }
    for (int i = id; i < n; i += step) {
        const int v       = listed[i];
        exchange->rows[i] = v;
        for (int c = 0; c < columns; ++c) {
            to[i * columns + c] = selected[static_cast<std::int64_t>(c) * rows + v];
        }
    }
}

__global__ void clear_kernel(float* __restrict__ out, std::int64_t stride, int rows, int columns) {
    const int step = gridDim.x * blockDim.x;
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < rows; v += step) {
        for (int c = 0; c < columns; ++c) { out[c * stride + v] = -kInf; }
    }
}

__global__ void merge_kernel(const Exchange* __restrict__ exchange, float* __restrict__ out,
                             std::int64_t stride, int rows, int columns) {
    const auto* from     = reinterpret_cast<const float*>(exchange + 1);
    const std::int32_t n = exchange->count;
    const int id         = blockIdx.x * blockDim.x + threadIdx.x;
    const int step       = gridDim.x * blockDim.x;
    if (n > kHeadScreenListRows) {
        for (int v = id; v < rows; v += step) {
            for (int c = 0; c < columns; ++c) {
                out[c * stride + v] = from[static_cast<std::int64_t>(c) * rows + v];
            }
        }
        return;
    }
    for (int i = id; i < n; i += step) {
        const int v = exchange->rows[i];
        for (int c = 0; c < columns; ++c) { out[c * stride + v] = from[i * columns + c]; }
    }
}

void require_head(const SplitBf16& weight, const char* op) {
    require(weight.high != nullptr && weight.low != nullptr && weight.rows != nullptr &&
                weight.exceptions != nullptr && weight.k == K && weight.n > 0 &&
                weight.n % kTileRows == 0,
            op, "a split head [rows, 3072], rows a multiple of 16, is required");
}

void screen_and_score(const HeadScreen& screen, const Tensor& x, HeadLeading leading, float* out,
                      std::int64_t stride, void* workspace, const std::int32_t* every,
                      cudaStream_t stream) {
    const SplitBf16& weight    = screen.weight;
    const std::int32_t columns = x.ne[1];
    const Workspace w          = workspace_of(workspace, weight.n, columns);
    const auto* vectors        = static_cast<const uint4*>(x.data);
    const int tiles            = weight.n / kTileRows;
    const int sms              = device_sms();
    const auto bound           = [&]<int N>() {
        using Part = ScanPart<N>;
        allow_shared(bound_kernel<N>, Part::shared(kEight * N));
        for (int part = 0; part < N; ++part) {
            CUDA_CHECK(pdl::launch_ordered({grid_of(tiles, 1, sms * (N > 2 ? 1 : 2)),
                                            dim3(kScanThreads), Part::shared(columns), stream},
                                                     bound_kernel<N>, weight, screen.norms, screen.scales,
                                                     static_cast<const std::uint16_t*>(x.data), columns, part,
                                                     w.bounds, w.tile_max, every));
        }
    };
    if (columns <= 8) {
        bound.template operator()<1>();
    } else if (columns <= 16) {
        bound.template operator()<2>();
    } else {
        bound.template operator()<4>();
    }
    const std::size_t votes = static_cast<std::size_t>(tiles) * sizeof(float);
    allow_shared(cut_kernel, votes);
    cut_kernel<<<columns, kVoteThreads, votes, stream>>>(weight, vectors, w.bounds, w.tile_max,
                                                         leading, w.cuts, w.count, every);
    const auto select = [&]<int NC>(int first) {
        constexpr std::size_t kShared = std::size_t{NC} * K * 2;
        allow_shared(select_kernel<NC>, kShared);
        CUDA_CHECK(pdl::launch_ordered(
            {grid_of(weight.n, kSelectThreads, sms * 8), dim3(kSelectThreads), kShared, stream},
            select_kernel<NC>, weight, vectors, columns, first, w.cuts, w.bounds, out, stride,
            w.count, w.rows, every));
    };
    for (int first = 0; first < columns; first += kEight) {
        switch (columns - first) {
        case 1:
            select.template operator()<1>(first);
            break;
        case 2:
            select.template operator()<2>(first);
            break;
        case 3:
            select.template operator()<3>(first);
            break;
        case 4:
            select.template operator()<4>(first);
            break;
        default:
            select.template operator()<kEight>(first);
        }
    }
}

} // namespace

std::size_t head_screen_bytes(std::int32_t rows) {
    require(rows > 0, "head_screen_bytes", "rows must be positive");
    return static_cast<std::size_t>(rows) * (kGroups + sizeof(float2));
}

HeadScreen head_screen_build(const SplitBf16& weight, void* storage) {
    constexpr const char* op = "head_screen_build";
    require_head(weight, op);
    require(detail::aligned_to(storage, 256), op, "storage must be 256-byte aligned");
    auto* codes  = static_cast<std::uint8_t*>(storage);
    auto* scales = reinterpret_cast<float2*>(codes + static_cast<std::size_t>(weight.n) * kGroups);
    build_kernel<<<std::min(weight.n, 4096), kGroups, 0, nullptr>>>(weight, codes, scales);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    return {weight, codes, scales};
}

std::size_t head_screen_workspace_bytes(std::int32_t rows, std::int32_t columns) {
    require(rows > 0 && columns > 0, "head_screen_workspace_bytes", "rows and columns, positive");
    const std::size_t per_column =
        static_cast<std::size_t>(rows) + static_cast<std::size_t>(rows / kTileRows);
    return (2 * kHeadScreenColumns + list_rows(rows) + per_column * columns) * sizeof(float);
}

void head_f32_screened(const HeadScreen& screen, const Tensor& x, HeadLeading leading, float* out,
                       std::int64_t stride, void* workspace, const std::int32_t* every,
                       cudaStream_t stream) {
    constexpr const char* op = "head_f32_screened";
    require_head(screen.weight, op);
    require(screen.norms != nullptr && screen.scales != nullptr, op, "a built screen is required");
    require(is_dense(x, DType::BF16) && x.ne[0] == K && x.ne[1] >= 1 &&
                x.ne[1] <= kHeadScreenColumns && x.ne[2] == 1 && x.ne[3] == 1 &&
                detail::aligned_to(x.data, 16),
            op, "x must be contiguous 16-byte aligned BF16 [K,T] of at most 32 columns");
    require(out != nullptr && stride >= screen.weight.n && detail::aligned_to(workspace, 256), op,
            "out with a stride of at least the rows, and a workspace, are required");
    screen_and_score(screen, x, leading, out, stride, workspace, every, stream);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t head_screen_exchange_bytes(std::int32_t rows, std::int32_t columns) {
    require(rows > 0 && columns > 0, "head_screen_exchange_bytes", "rows and columns, positive");
    return sizeof(Exchange) + static_cast<std::size_t>(rows) * columns * sizeof(float);
}

void head_screen_publish(const Tensor& selected, const void* workspace, void* exchange,
                         cudaStream_t stream) {
    require(is_dense(selected, DType::FP32) && workspace != nullptr && exchange != nullptr,
            "head_screen_publish", "the rows, their workspace and the exchange are required");
    const Workspace w = workspace_of(const_cast<void*>(workspace), selected.ne[0], selected.ne[1]);
    CUDA_CHECK(pdl::launch_ordered(
        {dim3(32), dim3(256), 0, stream}, publish_kernel, static_cast<const float*>(selected.data),
        w.count, w.rows, static_cast<Exchange*>(exchange), selected.ne[0], selected.ne[1]));
}

void head_screen_clear(float* out, std::int64_t stride, std::int32_t rows, std::int32_t columns,
                       cudaStream_t stream) {
    CUDA_CHECK(pdl::launch_ordered({grid_of(rows, 256, 1024), dim3(256), 0, stream}, clear_kernel,
                                   out, stride, rows, columns));
}

void head_screen_merge(const void* exchange, float* out, std::int64_t stride, std::int32_t rows,
                       std::int32_t columns, cudaStream_t stream) {
    require(exchange != nullptr && out != nullptr && columns >= 1 && columns <= kHeadScreenColumns,
            "head_screen_merge", "the exchange and 1 to 32 columns are required");
    CUDA_CHECK(pdl::launch_ordered({dim3(32), dim3(256), 0, stream}, merge_kernel,
                                   static_cast<const Exchange*>(exchange), out, stride, rows,
                                   columns));
}

} // namespace ninfer::ops
