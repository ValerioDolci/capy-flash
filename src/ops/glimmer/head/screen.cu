// ninfer::ops - a drafter's candidates through a screen of the head (glimmer_head_screen.h): the
// scan of the screen, the cut and the rows that reach it, their logits from the head, the 16 best.
#include "ninfer/ops/glimmer_head_screen.h"

#include "core/device.h"
#include "ops/common/validate.h"
#include "ops/glimmer/head/launch.h"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_format.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

using Key = unsigned long long;

constexpr int kK           = detail::kGlimmerHidden;
constexpr int kWarpK       = 512; // the weights of a warp, and of a step
constexpr int kWarps       = kK / kWarpK;
constexpr int kScanThreads = kWarps * 32;
constexpr int kTileRows    = 16;
constexpr int kBlocks      = kWarpK / 32; // products of 32 weights of a warp
constexpr int kQuads       = 2;           // uint4 of a lane: 16 products of 16 bits
constexpr int kGroups      = kK / 16;     // NVFP4 scale groups of a row
constexpr int kCutTiles    = 128;         // tiles whose maxima reach a column's cut, at least
constexpr int kListTiles   = 256;         // the most that are kept, and the rows of a list
constexpr int kListRows    = kListTiles * kTileRows;
constexpr int kTop         = 16;
constexpr int kSample      = 16; // every such row enters the columns' scales
constexpr int kScoreWarps  = 8;

struct Workspace {
    signed char* x;        // [C][K]
    float2* factors;       // [C][kWarps]
    __nv_bfloat16* approx; // [C][V]
    float* tile_max;       // [C][V / 16]
    int* count;            // [C]
    int* rows;             // [C][kListRows]
    Key* keys;             // [C][kListRows]
};

constexpr std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

std::size_t workspace_layout(std::byte* base, std::size_t rows, std::size_t columns, Workspace* w) {
    std::size_t at  = 0;
    const auto take = [&](std::size_t bytes) {
        std::byte* p = base == nullptr ? nullptr : base + at;
        at += aligned(bytes);
        return p;
    };
    Workspace out{};
    out.keys     = reinterpret_cast<Key*>(take(columns * kListRows * sizeof(Key)));
    out.factors  = reinterpret_cast<float2*>(take(columns * kWarps * sizeof(float2)));
    out.count    = reinterpret_cast<int*>(take(columns * sizeof(int)));
    out.rows     = reinterpret_cast<int*>(take(columns * kListRows * sizeof(int)));
    out.tile_max = reinterpret_cast<float*>(take(columns * (rows / kTileRows) * sizeof(float)));
    out.approx   = reinterpret_cast<__nv_bfloat16*>(take(columns * rows * sizeof(__nv_bfloat16)));
    out.x        = reinterpret_cast<signed char*>(take(columns * kK));
    if (w != nullptr) { *w = out; }
    return at;
}

void require(bool condition, const char* op, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

int device_sms() {
    int device = 0, sms = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    return sms;
}

// A load that does not displace L1 (a scan reads every sign once).
__device__ __forceinline__ uint4 stream_load(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// c += a b: A [16, 32] and B [32, 8] in 8 bits, a lane's fragments as the PTX manual lays them out.
__device__ __forceinline__ void mma_u8s8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2,
                                         unsigned a3, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <class T>
__device__ __forceinline__ T warp_sum(T a) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { a += __shfl_xor_sync(~0U, a, o); }
    return a;
}

__device__ __forceinline__ float warp_max(float a) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { a = fmaxf(a, __shfl_xor_sync(~0U, a, o)); }
    return a;
}

// The larger key is the larger value and, among equal values, the lower id; 0 is an empty place.
__device__ __forceinline__ Key top_key(float value, int id) {
    unsigned u = __float_as_uint(value);
    u          = (u & 0x80000000U) != 0 ? ~u : (u | 0x80000000U);
    return (Key(u) << 32) | Key(0xFFFFFFFFU - unsigned(id));
}

__device__ __forceinline__ float key_value(Key key) {
    const auto u = unsigned(key >> 32);
    return __uint_as_float((u & 0x80000000U) != 0 ? (u & 0x7FFFFFFFU) : ~u);
}

__device__ __forceinline__ int key_id(Key key) {
    return int(0xFFFFFFFFU - unsigned(key & 0xFFFFFFFFULL));
}

// The 16 weights of scale group `group` of row v, before the weight divisor.
__device__ __forceinline__ void group_weights(const std::uint8_t* codes, const std::uint8_t* scales,
                                              int v, int group, float (&w)[16]) {
    const auto pair = load_vec<uint2>(codes + std::size_t(v) * (kK / 2) + group * 8);
    const float s =
        detail::decode_nvfp4_e4m3(scales[detail::nvfp4_scale_byte_offset(v, group, kK)]);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned word = j < 4 ? pair.x : pair.y;
        const float2 two    = detail::decode_nvfp4_e2m1x2(std::uint8_t(word >> (8 * (j % 4))));
        w[2 * j]            = two.x * s;
        w[2 * j + 1]        = two.y * s;
    }
}

// ---- Load-time build ----------------------------------------------------------------------------

// One thread per scale group: the mean |W| of its 16 columns over the sampled rows.
__global__ void scales_kernel(const std::uint8_t* __restrict__ codes,
                              const std::uint8_t* __restrict__ weight_scales,
                              float* __restrict__ scales, int rows) {
    const int group = blockIdx.x * blockDim.x + threadIdx.x;
    if (group >= kGroups) { return; }
    float sum[16] = {};
    for (int v = 0; v < rows; v += kSample) {
        float w[16];
        group_weights(codes, weight_scales, v, group, w);
        for (int j = 0; j < 16; ++j) { sum[j] += fabsf(w[j]); }
    }
    for (int j = 0; j < 16; ++j) { scales[group * 16 + j] = sum[j]; }
}

__global__ void normalize_kernel(float* scales) {
    __shared__ float sums[kWarps];
    const int tid = threadIdx.x;
    float sum     = 0;
    for (int j = 0; j < 16; ++j) { sum += scales[tid * 16 + j]; }
    sum = warp_sum(sum);
    if (tid % 32 == 0) { sums[tid / 32] = sum; }
    __syncthreads();
    sum = 0;
    for (int p = 0; p < kWarps; ++p) { sum += sums[p]; }
    __syncthreads();
    const float factor = sum > 0 ? kK / sum : 0.0F;
    for (int j = 0; j < 16; ++j) { scales[tid * 16 + j] *= factor; }
}

// One row per block, one thread per scale group. `signs` is zero on entry (rows share its words).
__global__ void signs_kernel(const std::uint8_t* __restrict__ codes,
                             const std::uint8_t* __restrict__ weight_scales,
                             const float* __restrict__ scales, unsigned* __restrict__ signs,
                             __nv_bfloat16* __restrict__ steps, float alpha, int rows) {
    const int group = threadIdx.x, warp = group / 32;
    for (int v = blockIdx.x; v < rows; v += gridDim.x) {
        float w[16];
        group_weights(codes, weight_scales, v, group, w);
        const int row = v % kTileRows, product = (group % 32) / 2;
        const int shift = 4 * (product % 2) + 2 * (group % 2) + row / 8;
        const std::size_t quad =
            ((std::size_t(v / kTileRows) * kWarps + warp) * kQuads + product / 8) * 32;
        float ww = 0, sw = 0;
        for (int t = 0; t < 4; ++t) {
            unsigned bits = 0;
            for (int j = 0; j < 4; ++j) {
                const float a = w[4 * t + j];
                bits |= (a >= 0 ? 1U : 0U) << (8 * j + shift);
                ww += a * a;
                sw += fabsf(a) * scales[group * 16 + 4 * t + j];
            }
            atomicOr(signs + (quad + (row % 8) * 4 + t) * 4 + (product / 2) % 4, bits);
        }
        ww = warp_sum(ww);
        sw = warp_sum(sw);
        if (group % 32 == 0) {
            steps[((std::size_t(v / kTileRows) * kWarps + warp) * 8 + row % 8) * 2 + row / 8] =
                __float2bfloat16_rn(sw > 0 ? alpha * ww / sw : 0.0F);
        }
    }
}

// ---- Scan ---------------------------------------------------------------------------------------

// One block per column, a warp per 512 weights: x times the columns' scales in int8 with one scale
// per warp, and what a warp's integer sum is multiplied by and what is added to it (the bits 0, 1
// stand for -1, 1).
__global__ void prepare_kernel(const __nv_bfloat16* __restrict__ x,
                               const float* __restrict__ scales, signed char* __restrict__ codes,
                               float2* __restrict__ factors) {
    const int tid = threadIdx.x, column = blockIdx.x;
    const std::size_t at = std::size_t(column) * kK + tid * 16;
    float v[16];
    float m = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        v[j] = __bfloat162float(x[at + j]) * scales[tid * 16 + j];
        m    = fmaxf(m, fabsf(v[j]));
    }
    m             = warp_max(m);
    const float s = m > 0 ? m / 127.0F : 1.0F, inverse = 1.0F / s;
    int sum = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int q   = static_cast<int>(rintf(v[j] * inverse));
        codes[at + j] = static_cast<signed char>(q);
        sum += q;
    }
    sum = warp_sum(sum);
    if (tid % 32 == 0) {
        factors[column * kWarps + tid / 32] = make_float2(2.0F * s, -s * static_cast<float>(sum));
    }
}

// The screen times x on the tensor cores, a tile of 16 rows per step and F fragments of 8 columns;
// the next tile is loaded ahead.
template <int F>
__global__ void __launch_bounds__(kScanThreads, F == 1 ? 2 : 1)
    scan_kernel(const uint4* __restrict__ signs, const unsigned* __restrict__ steps,
                const signed char* __restrict__ x, const float2* __restrict__ factors,
                __nv_bfloat16* __restrict__ approx, float* __restrict__ tile_max, int rows,
                int valid_rows, int columns) {
    __shared__ float part[kWarps][kTileRows][8 * F];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int tiles = rows / kTileRows;
    unsigned b[kBlocks][F][2];
    float2 factor[F][2];
#pragma unroll
    for (int f = 0; f < F; ++f) {
#pragma unroll
        for (int i = 0; i < kBlocks; ++i) {
            const int column = 8 * f + g;
            const auto* at   = reinterpret_cast<const unsigned*>(x + std::size_t(column) * kK +
                                                                 warp * kWarpK + i * 32) +
                             t;
            b[i][f][0] = column < columns ? at[0] : 0U;
            b[i][f][1] = column < columns ? at[4] : 0U;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int column = 8 * f + 2 * t + h;
            factor[f][h] =
                column < columns ? factors[column * kWarps + warp] : make_float2(0.0F, 0.0F);
        }
    }
    uint4 code[kQuads], next_code[kQuads];
    unsigned step = 0, next_step = 0;
    const auto load = [&](int tile, uint4(&c)[kQuads], unsigned& s) {
        const std::size_t at = std::size_t(tile) * kWarps + warp;
#pragma unroll
        for (int q = 0; q < kQuads; ++q) {
            c[q] = stream_load(signs + (at * kQuads + q) * 32 + lane);
        }
        s = steps[at * 8 + g];
    };
    int tile = blockIdx.x;
    if (tile < tiles) { load(tile, code, step); }
    for (; tile < tiles; tile += gridDim.x) {
        const int next = tile + gridDim.x;
        if (next < tiles) { load(next, next_code, next_step); }
        int c[F][4] = {};
#pragma unroll
        for (int i = 0; i < kBlocks; ++i) {
            const uint4 q           = code[i / 8];
            const unsigned words[4] = {q.x, q.y, q.z, q.w};
            const unsigned w        = words[(i / 2) % 4] >> (4 * (i % 2));
            const unsigned a0 = w & 0x01010101U, a1 = (w >> 1) & 0x01010101U,
                           a2 = (w >> 2) & 0x01010101U, a3 = (w >> 3) & 0x01010101U;
#pragma unroll
            for (int f = 0; f < F; ++f) { mma_u8s8(c[f], a0, a1, a2, a3, b[i][f][0], b[i][f][1]); }
        }
        const float s0 = __uint_as_float(step << 16), s1 = __uint_as_float(step & 0xFFFF0000U);
#pragma unroll
        for (int f = 0; f < F; ++f) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float2 to       = factor[f][h];
                const int at          = 8 * f + 2 * t + h;
                part[warp][g][at]     = s0 * fmaf(to.x, static_cast<float>(c[f][h]), to.y);
                part[warp][g + 8][at] = s1 * fmaf(to.x, static_cast<float>(c[f][2 + h]), to.y);
            }
        }
        __syncthreads();
        if (tid < kTileRows * 8 * F) {
            const int row = tid % kTileRows, column = tid / kTileRows;
            const int v = tile * kTileRows + row;
            float m     = 0;
#pragma unroll
            for (int p = 0; p < kWarps; ++p) { m += part[p][row][column]; }
            const __nv_bfloat16 value =
                __float2bfloat16_rn(v < valid_rows && column < columns ? m : -INFINITY);
            m = __bfloat162float(value);
            if (column < columns) { approx[std::size_t(column) * rows + v] = value; }
#pragma unroll
            for (int o = kTileRows / 2; o > 0; o >>= 1) {
                m = fmaxf(m, __shfl_xor_sync(~0U, m, o));
            }
            if (row == 0 && column < columns) { tile_max[std::size_t(column) * tiles + tile] = m; }
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < kQuads; ++q) { code[q] = next_code[q]; }
        step = next_step;
    }
}

// ---- Selection ----------------------------------------------------------------------------------

// One block per column: the cut, which the maxima of at least kCutTiles tiles reach, and the rows
// that reach it. Their set does not depend on the order in which the threads find them. A bisection
// that leaves more than kListTiles tiles after 12 steps goes on, for 24 at most; of the equal
// maxima that are still too many the first by index are kept.
__global__ void __launch_bounds__(1024)
    cut_kernel(const float* __restrict__ tile_max, const __nv_bfloat16* __restrict__ approx,
               int* __restrict__ count, int* __restrict__ list, int tiles, int rows) {
    const int tid = threadIdx.x, column = blockIdx.x;
    extern __shared__ float vals[];
    __shared__ int counts[32];
    __shared__ float extremes[32][2];
    __shared__ int found[2];
    __shared__ int kept[kListTiles];
    float lo = INFINITY, hi = -INFINITY;
    for (int i = tid; i < tiles; i += 1024) {
        const float v = tile_max[std::size_t(column) * tiles + i];
        vals[i]       = v;
        if (v > -INFINITY) { lo = fminf(lo, v); }
        hi = fmaxf(hi, v);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lo = fminf(lo, __shfl_xor_sync(~0U, lo, o));
        hi = fmaxf(hi, __shfl_xor_sync(~0U, hi, o));
    }
    if (tid % 32 == 0) {
        extremes[tid / 32][0] = lo;
        extremes[tid / 32][1] = hi;
    }
    if (tid == 0) { found[0] = found[1] = 0; }
    __syncthreads();
    for (int j = 0; j < 32; ++j) {
        lo = fminf(lo, extremes[j][0]);
        hi = fmaxf(hi, extremes[j][1]);
    }
    __syncthreads();
    int reached = tiles; // tiles whose maxima reach lo
    for (int step = 0; step < 12 || (reached > kListTiles && step < 24); ++step) {
        const float middle = 0.5F * (lo + hi);
        int n              = 0;
        for (int i = tid; i < tiles; i += 1024) { n += vals[i] >= middle; }
        n = warp_sum(n);
        if (tid % 32 == 0) { counts[tid / 32] = n; }
        __syncthreads();
        n = 0;
        for (int j = 0; j < 32; ++j) { n += counts[j]; }
        if (n >= kCutTiles) {
            lo      = middle;
            reached = n;
        } else {
            hi = middle;
        }
        __syncthreads();
    }
    for (int i = tid; i < tiles; i += 1024) {
        if (vals[i] >= lo) {
            const int slot = atomicAdd(&found[0], 1);
            if (slot < kListTiles) { kept[slot] = i; }
        }
    }
    __syncthreads();
    if (tid == 0 && found[0] > kListTiles) {
        for (int i = 0, slot = 0; slot < kListTiles; ++i) {
            if (vals[i] >= lo) { kept[slot++] = i; }
        }
    }
    __syncthreads();
    const int items = min(found[0], kListTiles) * kTileRows;
    for (int i = tid; i < items; i += 1024) {
        const int v = kept[i / kTileRows] * kTileRows + i % kTileRows;
        if (__bfloat162float(approx[std::size_t(column) * rows + v]) >= lo) {
            list[std::size_t(column) * kListRows + atomicAdd(&found[1], 1)] = v;
        }
    }
    __syncthreads();
    if (tid == 0) { count[column] = found[1]; }
}

// Grid (parts, C), a warp per row: the logits of the rows on a column's list, as keys.
__global__ void __launch_bounds__(kScoreWarps * 32)
    score_kernel(const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
                 const __nv_bfloat16* __restrict__ x, const int* __restrict__ count,
                 const int* __restrict__ list, Key* __restrict__ keys, float alpha, int first) {
    __shared__ uint4 staged[kK / 8];
    const int tid = threadIdx.x, lane = tid & 31, column = blockIdx.y;
    const auto* from = reinterpret_cast<const uint4*>(x + std::size_t(column) * kK);
    for (int i = tid; i < kK / 8; i += kScoreWarps * 32) { staged[i] = from[i]; }
    __syncthreads();
    const auto* xs = reinterpret_cast<const __nv_bfloat162*>(staged);
    const int n    = count[column];
    for (int i = blockIdx.x * kScoreWarps + tid / 32; i < n; i += gridDim.x * kScoreWarps) {
        const int v = list[std::size_t(column) * kListRows + i];
        float sum   = 0;
#pragma unroll 4
        for (int group = lane; group < kGroups; group += 32) {
            float w[16];
            group_weights(codes, scales, v, group, w);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 two = __bfloat1622float2(xs[group * 8 + j]);
                sum              = fmaf(w[2 * j], two.x, sum);
                sum              = fmaf(w[2 * j + 1], two.y, sum);
            }
        }
        sum = warp_sum(sum) * alpha;
        if (lane == 0) {
            keys[std::size_t(column) * kListRows + i] =
                top_key(__bfloat162float(__float2bfloat16_rn(sum)), first + v);
        }
    }
}

// Grid (C), one warp: the 16 best of the column's keys, into slot `slot` (other slots zero). An
// empty place holds a row all the same, since the ids that leave here index the selector's
// codebooks.
__global__ void __launch_bounds__(32)
    best_kernel(const Key* __restrict__ keys, const int* __restrict__ count, int columns, int first,
                int slot, int slots, float* __restrict__ pairs) {
    const int column = blockIdx.x, lane = threadIdx.x, n = count[column];
    Key list[kTop] = {};
    for (int i = lane; i < n; i += 32) {
        const Key key = keys[std::size_t(column) * kListRows + i];
        if (key <= list[kTop - 1]) { continue; }
        list[kTop - 1] = key;
#pragma unroll
        for (int k = kTop - 1; k > 0; --k) {
            const Key above = list[k - 1], below = list[k];
            list[k - 1] = above > below ? above : below;
            list[k]     = above > below ? below : above;
        }
    }
#pragma unroll 1
    for (int k = 0; k < kTop; ++k) {
        Key best = list[0];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const Key other = __shfl_xor_sync(~0U, best, o);
            best            = other > best ? other : best;
        }
        if (best != 0 && list[0] == best) {
#pragma unroll
            for (int j = 0; j + 1 < kTop; ++j) { list[j] = list[j + 1]; }
            list[kTop - 1] = 0;
        }
        if (lane < slots) {
            float* p          = pairs + ((std::size_t(lane) * columns + column) * kTop + k) * 2;
            const float value = best != 0 ? key_value(best) : -INFINITY;
            const int id      = best != 0 ? key_id(best) : first + k;
            p[0]              = lane == slot ? value : 0.0F;
            p[1]              = lane == slot ? static_cast<float>(id) : 0.0F;
        }
    }
}

std::size_t sign_bytes(std::int32_t rows) { return std::size_t(rows) * (kK / 8); }

std::size_t step_bytes(std::int32_t rows) {
    return aligned(std::size_t(rows) * kWarps * sizeof(__nv_bfloat16));
}

bool registered_rows(std::int32_t rows) {
    return rows == detail::kGlimmerHeadRowsTp2 || rows == detail::kGlimmerHeadRowsTp1;
}

} // namespace

std::size_t glimmer_head_screen_bytes(std::int32_t rows) {
    require(registered_rows(rows), "glimmer_head_screen_bytes", "rows must be 101120 or 202240");
    return sign_bytes(rows) + step_bytes(rows) + kK * sizeof(float);
}

GlimmerHeadScreen glimmer_head_screen_build(const Weight& head, std::int32_t valid_rows,
                                            void* storage) {
    constexpr const char* op = "glimmer_head_screen_build";
    (void)detail::validate_nvfp4_weight(head, op);
    require(registered_rows(head.n) && head.k == kK, op, "head must be [101120 or 202240, 6656]");
    require(valid_rows >= 1 && valid_rows <= head.n, op, "valid_rows must be in [1, rows]");
    require(storage != nullptr && detail::aligned_to(storage, 16), op,
            "storage must be 16-byte aligned");
    auto* base         = static_cast<std::byte*>(storage);
    auto* signs        = reinterpret_cast<unsigned*>(base);
    auto* steps        = reinterpret_cast<__nv_bfloat16*>(base + sign_bytes(head.n));
    auto* scales       = reinterpret_cast<float*>(base + sign_bytes(head.n) + step_bytes(head.n));
    const auto* codes  = static_cast<const std::uint8_t*>(head.qdata);
    const auto* planes = static_cast<const std::uint8_t*>(head.scales);
    CUDA_CHECK(cudaMemset(signs, 0, sign_bytes(head.n)));
    scales_kernel<<<(kGroups + 31) / 32, 32>>>(codes, planes, scales, valid_rows);
    CUDA_CHECK(cudaGetLastError());
    normalize_kernel<<<1, kGroups>>>(scales);
    CUDA_CHECK(cudaGetLastError());
    signs_kernel<<<std::min(head.n, 4096), kGroups>>>(codes, planes, scales, signs, steps,
                                                      1.0F / head.weight_scale_divisor, head.n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    return {head, valid_rows, signs, steps, scales};
}

std::size_t glimmer_head_screen_workspace_bytes(std::int32_t rows, std::int32_t columns) {
    require(registered_rows(rows) && columns >= 1 && columns <= kGlimmerHeadScreenColumns,
            "glimmer_head_screen_workspace_bytes", "rows or columns out of range");
    return workspace_layout(nullptr, std::size_t(rows), std::size_t(columns), nullptr);
}

void glimmer_head_screen_top16(const GlimmerHeadScreen& screen, const Tensor& x, std::int32_t first,
                               std::int32_t slot, Tensor& pairs, WorkspaceArena& workspace,
                               cudaStream_t stream) {
    constexpr const char* op   = "glimmer_head_screen_top16";
    const Weight& head         = screen.weight;
    const std::int32_t columns = x.ne[1], slots = pairs.ne[3];
    require(screen.signs != nullptr && screen.steps != nullptr && screen.scales != nullptr, op,
            "a built screen is required");
    require(x.data != nullptr && x.dtype == DType::BF16 && x.ne[0] == kK && columns >= 1 &&
                columns <= kGlimmerHeadScreenColumns && x.ne[2] == 1 && x.ne[3] == 1 &&
                x.is_contiguous() && detail::aligned_to(x.data, 16),
            op, "x must be 16-byte aligned contiguous BF16 [6656, 1..16]");
    require(pairs.data != nullptr && pairs.dtype == DType::FP32 && pairs.ne[0] == 2 &&
                pairs.ne[1] == kTop && pairs.ne[2] == columns && slots >= 1 && slots <= 32 &&
                pairs.is_contiguous(),
            op, "pairs must be contiguous FP32 [2, 16, C, slots]");
    require(slot >= 0 && slot < slots && first >= 0, op, "slot or first out of range");
    Workspace w{};
    workspace_layout(
        static_cast<std::byte*>(
            workspace.alloc_bytes(glimmer_head_screen_workspace_bytes(head.n, columns)).data),
        std::size_t(head.n), std::size_t(columns), &w);
    const int row_tiles = head.n / kTileRows, sms = device_sms();
    const auto* states = static_cast<const __nv_bfloat16*>(x.data);
    prepare_kernel<<<unsigned(columns), kScanThreads, 0, stream>>>(states, screen.scales, w.x,
                                                                   w.factors);
    CUDA_CHECK(cudaGetLastError());
    const auto scan = [&]<int F>() {
        scan_kernel<F>
            <<<unsigned(std::min(row_tiles, sms * (F == 1 ? 2 : 1))), kScanThreads, 0, stream>>>(
                static_cast<const uint4*>(screen.signs), static_cast<const unsigned*>(screen.steps),
                w.x, w.factors, w.approx, w.tile_max, head.n, screen.valid_rows, columns);
    };
    if (columns <= 8) {
        scan.template operator()<1>();
    } else {
        scan.template operator()<2>();
    }
    CUDA_CHECK(cudaGetLastError());
    const std::size_t shared = std::size_t(row_tiles) * sizeof(float);
    CUDA_CHECK(cudaFuncSetAttribute(cut_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(shared)));
    cut_kernel<<<unsigned(columns), 1024, shared, stream>>>(w.tile_max, w.approx, w.count, w.rows,
                                                            row_tiles, head.n);
    CUDA_CHECK(cudaGetLastError());
    const int parts = std::max(1, sms / columns);
    score_kernel<<<dim3(unsigned(parts), unsigned(columns)), kScoreWarps * 32, 0, stream>>>(
        static_cast<const std::uint8_t*>(head.qdata), static_cast<const std::uint8_t*>(head.scales),
        states, w.count, w.rows, w.keys, 1.0F / head.weight_scale_divisor, first);
    CUDA_CHECK(cudaGetLastError());
    best_kernel<<<unsigned(columns), 32, 0, stream>>>(w.keys, w.count, columns, first, slot, slots,
                                                      static_cast<float*>(pairs.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
