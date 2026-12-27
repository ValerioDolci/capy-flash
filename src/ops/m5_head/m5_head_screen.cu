// ninfer::ops - the leading logits of the Mistral 5 output head (m5_head_screen.h).
#include "ninfer/ops/m5_head_screen.h"

#include "core/device.h"
#include "ops/common/validate.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr float kInf         = INFINITY;
constexpr int kPhases        = 6; // K / 512, also the warps of a scan block
constexpr int kHeadK         = kPhases * 512;
constexpr int kGroup         = 64; // weights of one step
constexpr int kGroups        = kHeadK / kGroup;
constexpr int kScanThreads   = kPhases * 32;
constexpr int kTileRows      = kHeadScreenTile;
constexpr int kScanBlocks    = 3;            // per SM
constexpr int kTileQuads     = kHeadK / 128; // a quad: 32 lanes of one uint4
constexpr int kSelectThreads = 256;
constexpr int kVectors       = kHeadK / 8; // uint4 of a BF16 row
constexpr float kDeviations  = 4.0F;       // of the screen's error: a row's margin
constexpr int kColumns       = kHeadScreenColumns;

struct ScanColumn {
    float norm; // ||x||
    float threshold;
};

struct Exchange {
    std::int32_t count;
    std::int32_t pad[3];
    std::int32_t rows[kHeadScreenListRows];
    float values[kHeadScreenListRows * kColumns];
};

// ScanColumn[8], the row counter, the list, x in int8 [T][K], per group and column its factor and
// offset [K / 64][T], the screened logits [T][rows], the tiles' maxima [T][rows / 16].
struct Workspace {
    ScanColumn* columns;
    std::int32_t* count;
    std::int32_t* rows;
    float* values;
    signed char* x;
    float2* factors;
    float* approx;
    float* tile_max;
};

constexpr std::size_t kWorkspaceX =
    512 + (sizeof(std::int32_t) + sizeof(float) * kColumns) * std::size_t{kHeadScreenListRows};

Workspace workspace_of(void* p, std::int64_t rows, std::int64_t k, std::int64_t columns) {
    auto* b = static_cast<std::byte*>(p);
    Workspace w{};
    w.columns  = reinterpret_cast<ScanColumn*>(b);
    w.count    = reinterpret_cast<std::int32_t*>(b + 256);
    w.rows     = reinterpret_cast<std::int32_t*>(b + 512);
    w.values   = reinterpret_cast<float*>(b + 512 + sizeof(std::int32_t) * kHeadScreenListRows);
    w.x        = reinterpret_cast<signed char*>(b + kWorkspaceX);
    w.factors  = reinterpret_cast<float2*>(b + kWorkspaceX + k * columns);
    w.approx   = reinterpret_cast<float*>(b + kWorkspaceX + 2 * k * columns);
    w.tile_max = w.approx + rows * columns;
    return w;
}

void require(bool condition, const char* op, const char* message) {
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

int grid_of(std::int64_t items, std::int64_t per_block, int cap) {
    return static_cast<int>(std::clamp<std::int64_t>((items + per_block - 1) / per_block, 1, cap));
}

// A 16-byte load that does not displace L1 (the weights are read once).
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

__device__ __forceinline__ float warp_sum(float a) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { a += __shfl_xor_sync(~0U, a, o); }
    return a;
}

// Where row v keeps the codes of weights [k, k + 4): bytes of `word`, from bit `shift`. In a tile a
// lane holds rows g and g + 8, weights 4 t and 16 + 4 t on of each 32: its fragment of A.
struct CodeBits {
    std::size_t word;
    int shift;
};

__device__ __forceinline__ CodeBits code_bits(int v, int k) {
    const int row = v % kTileRows, lane = (row & 7) * 4 + (k / 4) % 4;
    return {((static_cast<std::size_t>(v / kTileRows) * kTileQuads + k / 128) * 32 + lane) * 4 +
                (k / 32) % 4,
            2 * (2 * ((k / 16) % 2) + row / 8)};
}

// ---- Load-time build ----------------------------------------------------------------------------

// One row per block, one thread per group. `codes` is zero on entry (rows share its words).
__global__ void build_kernel(const __nv_bfloat16* __restrict__ w, unsigned* __restrict__ codes,
                             __half* __restrict__ steps, float* __restrict__ margin, int rows) {
    __shared__ float residual[kGroups];
    const int g = threadIdx.x;
    for (int v = blockIdx.x; v < rows; v += gridDim.x) {
        const auto* row = w + static_cast<std::size_t>(v) * kHeadK + g * kGroup;
        float m         = 0;
        for (int j = 0; j < kGroup; ++j) { m = fmaxf(m, fabsf(__bfloat162float(row[j]))); }
        const float half   = 0.5F * m;
        const auto code_of = [&](float a) {
            const bool far = fabsf(a) >= half;
            return a < 0 ? (far ? 0U : 1U) : (far ? 3U : 2U);
        };
        // The step that makes the error orthogonal to the weights: a row that leads is aligned with
        // x, and any other step would shift its estimate.
        float ww = 0, wc = 0;
        for (int four = 0; four < kGroup; four += 4) {
            unsigned bytes = 0;
            for (int j = 0; j < 4; ++j) {
                const float a       = __bfloat162float(row[four + j]);
                const unsigned code = code_of(a);
                bytes |= code << (8 * j);
                ww += a * a;
                wc += a * (static_cast<float>(code) - 1.5F);
            }
            const CodeBits to = code_bits(v, g * kGroup + four);
            atomicOr(codes + to.word, bytes << to.shift);
        }
        const __half h   = __float2half(wc > 0 ? ww / wc : 0.0F);
        const float step = __half2float(h);
        float e          = 0;
        for (int j = 0; j < kGroup; ++j) {
            const float a = __bfloat162float(row[j]);
            const float r = a - step * (static_cast<float>(code_of(a)) - 1.5F);
            e += r * r;
        }
        steps[static_cast<std::size_t>(v) * kGroups + g] = h;
        residual[g]                                      = e;
        __syncthreads();
        if (g == 0) {
            e = 0;
            for (int i = 0; i < kGroups; ++i) { e += residual[i]; }
            margin[v] = kDeviations * sqrtf(e / static_cast<float>(kHeadK));
        }
        __syncthreads();
    }
}

// ---- Scan ---------------------------------------------------------------------------------------

// One block per column, a thread per group: x in int8 with a scale per group, what a group's
// integer sum is multiplied by and what is added to it (the codes 0..3 stand for -1.5..1.5), and
// ||x||.
__global__ void prepare_kernel(const __nv_bfloat16* __restrict__ x, signed char* __restrict__ codes,
                               float2* __restrict__ factors, ScanColumn* __restrict__ columns,
                               const std::int32_t* __restrict__ every) {
    if (every != nullptr && *every != 0) { return; }
    __shared__ float square[kGroups];
    const int g = threadIdx.x, c = blockIdx.x;
    const std::size_t at = static_cast<std::size_t>(c) * kHeadK + g * kGroup;
    float v[kGroup];
    float m = 0, n = 0;
    for (int j = 0; j < kGroup; ++j) {
        v[j] = __bfloat162float(x[at + j]);
        m    = fmaxf(m, fabsf(v[j]));
        n    = fmaf(v[j], v[j], n);
    }
    const float s = m > 0 ? m / 127.0F : 1.0F;
    int sum       = 0;
    for (int j = 0; j < kGroup; ++j) {
        const int q   = static_cast<int>(rintf(v[j] / s));
        codes[at + j] = static_cast<signed char>(q);
        sum += q;
    }
    factors[g * gridDim.x + c] = make_float2(s, -1.5F * s * static_cast<float>(sum));
    square[g]                  = n;
    __syncthreads();
    if (g == 0) {
        n = 0;
        for (int i = 0; i < kGroups; ++i) { n += square[i]; }
        columns[c].norm = sqrtf(n);
    }
}

// The screen times x on the tensor cores, a tile of 16 rows per step: a warp takes 512 weights of
// its rows, the next tile is loaded ahead.
template <int T>
__global__ void __launch_bounds__(kScanThreads, kScanBlocks)
    scan_kernel(const uint4* __restrict__ codes, const uint4* __restrict__ steps,
                const signed char* __restrict__ x, const float2* __restrict__ factors,
                float* __restrict__ approx, float* __restrict__ tile_max, int rows,
                const std::int32_t* __restrict__ every) {
    if (every != nullptr && *every != 0) { return; }
    constexpr int kQuads  = kTileQuads / kPhases; // of a warp
    constexpr int kBlocks = 4 * kQuads;           // of 32 weights
    __shared__ float2 factor[kGroups][T];
    __shared__ float part[kPhases][kTileRows][T];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int tiles = rows / kTileRows, first_group = warp * (kGroups / kPhases);
    for (int i = tid; i < kGroups * T; i += kScanThreads) { factor[i / T][i % T] = factors[i]; }
    unsigned b[kBlocks][2];
    for (int i = 0; i < kBlocks; ++i) {
        const auto* at = reinterpret_cast<const unsigned*>(
                             x + static_cast<std::size_t>(g) * kHeadK + warp * 512 + i * 32) +
                         t;
        b[i][0] = g < T ? at[0] : 0U;
        b[i][1] = g < T ? at[4] : 0U;
    }
    uint4 code[kQuads], next_code[kQuads], step[2], next_step[2];
    const auto load = [&](int tile, uint4(&c)[kQuads], uint4(&s)[2]) {
        const uint4* from =
            codes + (static_cast<std::size_t>(tile) * kTileQuads + warp * kQuads) * 32;
#pragma unroll
        for (int q = 0; q < kQuads; ++q) { c[q] = stream_load(from + q * 32 + lane); }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            s[h] = stream_load(
                steps + (static_cast<std::size_t>(tile) * kTileRows + g + 8 * h) * kPhases + warp);
        }
    };
    int tile = blockIdx.x;
    if (tile < tiles) { load(tile, code, step); }
    __syncthreads();
    for (; tile < tiles; tile += gridDim.x) {
        const int next = tile + gridDim.x;
        if (next < tiles) { load(next, next_code, next_step); }
        float sum[4] = {};
#pragma unroll
        for (int j = 0; j < kGroups / kPhases; ++j) {
            int c[4] = {};
#pragma unroll
            for (int i = 2 * j; i < 2 * j + 2; ++i) {
                const uint4 q           = code[i / 4];
                const unsigned words[4] = {q.x, q.y, q.z, q.w};
                const unsigned w        = words[i % 4];
                mma_u8s8(c, w & 0x03030303U, (w >> 2) & 0x03030303U, (w >> 4) & 0x03030303U,
                         (w >> 6) & 0x03030303U, b[i][0], b[i][1]);
            }
            const auto half_of = [&](const uint4& s) {
                const unsigned words[4] = {s.x, s.y, s.z, s.w};
                const unsigned w        = words[j / 2];
                return __half2float(__ushort_as_half(
                    static_cast<unsigned short>(j % 2 == 0 ? w & 0xFFFFU : w >> 16)));
            };
            const float s0 = half_of(step[0]), s1 = half_of(step[1]);
            if (2 * t < T) {
                const float2 f = factor[first_group + j][2 * t];
                sum[0]         = fmaf(s0, fmaf(f.x, static_cast<float>(c[0]), f.y), sum[0]);
                sum[2]         = fmaf(s1, fmaf(f.x, static_cast<float>(c[2]), f.y), sum[2]);
            }
            if (2 * t + 1 < T) {
                const float2 f = factor[first_group + j][2 * t + 1];
                sum[1]         = fmaf(s0, fmaf(f.x, static_cast<float>(c[1]), f.y), sum[1]);
                sum[3]         = fmaf(s1, fmaf(f.x, static_cast<float>(c[3]), f.y), sum[3]);
            }
        }
        if (2 * t < T) {
            part[warp][g][2 * t]     = sum[0];
            part[warp][g + 8][2 * t] = sum[2];
        }
        if (2 * t + 1 < T) {
            part[warp][g][2 * t + 1]     = sum[1];
            part[warp][g + 8][2 * t + 1] = sum[3];
        }
        __syncthreads();
        if (warp <= (T - 1) / 2) {
            const int row = tid % kTileRows, c = tid / kTileRows;
            float m = -kInf;
            if (c < T) {
                m = 0;
#pragma unroll
                for (int p = 0; p < kPhases; ++p) { m += part[p][row][c]; }
                approx[static_cast<std::size_t>(c) * rows + tile * kTileRows + row] = m;
            }
#pragma unroll
            for (int o = kTileRows / 2; o > 0; o >>= 1) {
                m = fmaxf(m, __shfl_xor_sync(~0U, m, o));
            }
            if (row == 0 && c < T) { tile_max[static_cast<std::size_t>(c) * tiles + tile] = m; }
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < kQuads; ++q) { code[q] = next_code[q]; }
#pragma unroll
        for (int h = 0; h < 2; ++h) { step[h] = next_step[h]; }
    }
}

// ---- Selection ----------------------------------------------------------------------------------

// Per column what kHeadScreenTiles tile maxima reach.
__global__ void __launch_bounds__(1024)
    threshold_kernel(const float* __restrict__ tile_max, ScanColumn* __restrict__ columns,
                     std::int32_t* __restrict__ count, int tiles,
                     const std::int32_t* __restrict__ every) {
    const int tid = threadIdx.x, c = blockIdx.x;
    if (c == 0 && tid == 0) { *count = 0; }
    if (every != nullptr && *every != 0) { return; }
    extern __shared__ float vals[];
    __shared__ int counts[32];
    __shared__ float extremes[32][2];
    float lo = kInf, hi = -kInf;
    for (int i = tid; i < tiles; i += 1024) {
        const float v = tile_max[static_cast<std::size_t>(c) * tiles + i];
        vals[i]       = v;
        lo            = fminf(lo, v);
        hi            = fmaxf(hi, v);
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
    __syncthreads();
    for (int j = 0; j < 32; ++j) {
        lo = fminf(lo, extremes[j][0]);
        hi = fmaxf(hi, extremes[j][1]);
    }
    __syncthreads();
    for (int step = 0; step < 14; ++step) {
        const float middle = 0.5F * (lo + hi);
        int n              = 0;
        for (int i = tid; i < tiles; i += 1024) { n += vals[i] >= middle; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { n += __shfl_xor_sync(~0U, n, o); }
        if (tid % 32 == 0) { counts[tid / 32] = n; }
        __syncthreads();
        n = 0;
        for (int j = 0; j < 32; ++j) { n += counts[j]; }
        if (n >= kHeadScreenTiles) {
            lo = middle;
        } else {
            hi = middle;
        }
        __syncthreads();
    }
    if (tid == 0) { columns[c].threshold = lo; }
}

// A row's logits in head_f32's order of operations, one warp: a lane takes 8 consecutive weights
// every 256 with FMA, then a butterfly sum.
template <int T>
__device__ __forceinline__ void row_logits(const uint4* row, const uint4* xb, int lane,
                                           float (&acc)[T]) {
#pragma unroll
    for (int c = 0; c < T; ++c) { acc[c] = 0; }
#pragma unroll 4
    for (int i = lane; i < kVectors; i += 32) {
        const uint4 bits    = __ldcs(row + i);
        const auto* weights = reinterpret_cast<const __nv_bfloat162*>(&bits);
#pragma unroll
        for (int c = 0; c < T; ++c) {
            const uint4 xv      = xb[c * kVectors + i];
            const auto* columns = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 a = __bfloat1622float2(weights[j]);
                const float2 b = __bfloat1622float2(columns[j]);
                acc[c]         = fmaf(a.x, b.x, acc[c]);
                acc[c]         = fmaf(a.y, b.y, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < T; ++c) { acc[c] = warp_sum(acc[c]); }
}

// Each warp tests 32 rows, a lane each, then scores the kept ones. Its rows are 4 runs of 8, a
// quarter of the head apart: the kept ones cluster (common tokens have low IDs).
template <int T>
__global__ void __launch_bounds__(kSelectThreads)
    select_kernel(const uint4* __restrict__ w, const float* __restrict__ margin,
                  const uint4* __restrict__ x, const ScanColumn* __restrict__ columns,
                  const float* __restrict__ approx, float* __restrict__ out, std::int64_t stride,
                  int rows, std::int32_t* __restrict__ count, std::int32_t* __restrict__ list_rows,
                  float* __restrict__ list_values, const std::int32_t* __restrict__ every) {
    extern __shared__ uint4 xb[]; // [T][kVectors]
    const int lane = threadIdx.x & 31;
    const bool all = every != nullptr && *every != 0;
    for (int i = threadIdx.x; i < T * kVectors; i += kSelectThreads) { xb[i] = x[i]; }
    float threshold[T], norm[T];
#pragma unroll
    for (int c = 0; c < T; ++c) {
        threshold[c] = columns[c].threshold;
        norm[c]      = columns[c].norm;
    }
    __syncthreads();
    const int quarter = (rows + 31) / 32 * 8;
    const auto row_of = [&](int base, int l) { return base + l % 8 + l / 8 * quarter; };
    for (int base = (blockIdx.x * 8 + threadIdx.x / 32) * 8; base < quarter;
         base += gridDim.x * 64) {
        const int v = row_of(base, lane);
        bool keep   = false;
        if (v < rows) {
            keep = all;
            if (!all) {
                const float e = margin[v];
#pragma unroll
                for (int c = 0; c < T; ++c) {
                    // Not "<": a NaN keeps the row, as the full head would return it.
                    keep |= !(approx[static_cast<std::size_t>(c) * rows + v] + e * norm[c] <
                              threshold[c]);
                }
            }
            if (!keep) {
#pragma unroll
                for (int c = 0; c < T; ++c) { out[c * stride + v] = -kInf; }
            }
        }
        unsigned mask = __ballot_sync(~0U, keep);
        int slot      = 0;
        if (mask != 0U) {
            if (lane == 0) { slot = atomicAdd(count, __popc(mask)); }
            slot = __shfl_sync(~0U, slot, 0);
        }
        for (; mask != 0U; mask &= mask - 1, ++slot) {
            const int r = row_of(base, __ffs(mask) - 1);
            float acc[T];
            row_logits<T>(w + static_cast<std::size_t>(r) * kVectors, xb, lane, acc);
#pragma unroll
            for (int c = 0; c < T; ++c) {
                if (lane == c) {
                    out[c * stride + r] = acc[c];
                    if (slot < kHeadScreenListRows) { list_values[slot * T + c] = acc[c]; }
                }
            }
            if (lane == 0 && slot < kHeadScreenListRows) { list_rows[slot] = r; }
        }
    }
}

// ---- Peer exchange ------------------------------------------------------------------------------

__global__ void publish_kernel(const float* __restrict__ selected,
                               const std::int32_t* __restrict__ count,
                               const std::int32_t* __restrict__ rows,
                               const float* __restrict__ values, Exchange* __restrict__ exchange,
                               float* __restrict__ whole, std::int64_t elements, int columns) {
    const std::int32_t n = *count;
    const int id         = blockIdx.x * blockDim.x + threadIdx.x;
    const int step       = gridDim.x * blockDim.x;
    if (id == 0) { exchange->count = n; }
    if (n > kHeadScreenListRows) {
        for (std::int64_t i = id; i < elements; i += step) { whole[i] = selected[i]; }
        return;
    }
    for (int i = id; i < n; i += step) { exchange->rows[i] = rows[i]; }
    for (int i = id; i < n * columns; i += step) { exchange->values[i] = values[i]; }
}

__global__ void clear_kernel(float* __restrict__ out, std::int64_t stride, int rows, int columns) {
    const int step = gridDim.x * blockDim.x;
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < rows; v += step) {
        for (int c = 0; c < columns; ++c) { out[c * stride + v] = -kInf; }
    }
}

__global__ void merge_kernel(const Exchange* __restrict__ exchange, const float* __restrict__ whole,
                             float* __restrict__ out, std::int64_t stride, int rows, int columns) {
    const std::int32_t n = exchange->count;
    const int id         = blockIdx.x * blockDim.x + threadIdx.x;
    const int step       = gridDim.x * blockDim.x;
    if (n > kHeadScreenListRows) {
        for (int v = id; v < rows; v += step) {
            for (int c = 0; c < columns; ++c) {
                out[c * stride + v] = whole[static_cast<std::int64_t>(c) * rows + v];
            }
        }
        return;
    }
    for (int i = id; i < n; i += step) {
        const int v = exchange->rows[i];
        for (int c = 0; c < columns; ++c) {
            out[c * stride + v] = exchange->values[i * columns + c];
        }
    }
}

template <class F>
void with_columns(std::int32_t columns, F&& f) {
    switch (columns) {
    case 1:
        f.template operator()<1>();
        return;
    case 2:
        f.template operator()<2>();
        return;
    case 3:
        f.template operator()<3>();
        return;
    case 4:
        f.template operator()<4>();
        return;
    case 5:
        f.template operator()<5>();
        return;
    case 6:
        f.template operator()<6>();
        return;
    case 7:
        f.template operator()<7>();
        return;
    case 8:
        f.template operator()<8>();
        return;
    default:
        throw std::invalid_argument("head_f32_screened: 1 to 8 columns are required");
    }
}

std::size_t code_bytes(std::int32_t rows) { return static_cast<std::size_t>(rows) * kHeadK / 4; }

std::size_t step_bytes(std::int32_t rows) {
    return static_cast<std::size_t>(rows) * kGroups * sizeof(__half);
}

void require_rows(std::int32_t rows, std::int32_t k, const char* op) {
    require(k == kHeadK && rows >= kHeadScreenTiles * kTileRows && rows % kTileRows == 0, op,
            "a head [rows, 3072] with rows a multiple of 16, at least 1024, is required");
}

template <class Kernel>
void allow_shared(Kernel* kernel, std::size_t bytes) {
    if (bytes > 40U * 1024U) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(bytes)));
    }
}

} // namespace

std::size_t head_screen_bytes(std::int32_t rows, std::int32_t k) {
    require_rows(rows, k, "head_screen_bytes");
    return code_bytes(rows) + step_bytes(rows) + static_cast<std::size_t>(rows) * sizeof(float);
}

HeadScreen head_screen_build(const Weight& weight, void* storage) {
    constexpr const char* op = "head_screen_build";
    const void* plane        = weight.qdata != nullptr ? weight.qdata : weight.payload;
    require(weight.qtype == QType::BF16 && plane != nullptr &&
                weight.payload_bytes == 2ULL * static_cast<std::uint64_t>(weight.n) * weight.k &&
                reinterpret_cast<std::uintptr_t>(plane) % 16 == 0,
            op, "weight must be a contiguous 16-byte aligned BF16 [rows,K]");
    require_rows(weight.n, weight.k, op);
    require(storage != nullptr && reinterpret_cast<std::uintptr_t>(storage) % 16 == 0, op,
            "storage must be 16-byte aligned");
    auto* base   = static_cast<std::byte*>(storage);
    auto* codes  = reinterpret_cast<unsigned*>(base);
    auto* steps  = reinterpret_cast<__half*>(base + code_bytes(weight.n));
    auto* margin = reinterpret_cast<float*>(base + code_bytes(weight.n) + step_bytes(weight.n));
    CUDA_CHECK(cudaMemset(codes, 0, code_bytes(weight.n)));
    build_kernel<<<std::min(weight.n, 4096), kGroups>>>(static_cast<const __nv_bfloat16*>(plane),
                                                        codes, steps, margin, weight.n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    return {plane, codes, steps, margin, weight.n, weight.k};
}

std::size_t head_screen_workspace_bytes(std::int32_t rows, std::int32_t k, std::int32_t columns) {
    const auto t = static_cast<std::size_t>(columns);
    return kWorkspaceX + 2 * static_cast<std::size_t>(k) * t +
           static_cast<std::size_t>(rows + rows / kTileRows) * t * sizeof(float);
}

void head_f32_screened(const HeadScreen& screen, const Tensor& x, float* out, std::int64_t stride,
                       void* workspace, const std::int32_t* every, cudaStream_t stream) {
    constexpr const char* op = "head_f32_screened";
    require(screen.weight != nullptr && screen.codes != nullptr && screen.steps != nullptr &&
                screen.margin != nullptr,
            op, "a built screen is required");
    require_rows(screen.rows, screen.k, op);
    require(is_dense(x, DType::BF16) && x.ne[0] == screen.k && x.ne[2] == 1 && x.ne[3] == 1 &&
                reinterpret_cast<std::uintptr_t>(x.data) % 16 == 0,
            op, "x must be contiguous 16-byte aligned BF16 [K,T]");
    require(out != nullptr && stride >= screen.rows && workspace != nullptr, op,
            "out with a stride of at least the rows, and a workspace, are required");
    const std::int32_t columns = x.ne[1];
    const Workspace w          = workspace_of(workspace, screen.rows, screen.k, columns);
    const int tiles            = screen.rows / kTileRows;
    const int sms              = device_sms();
    with_columns(columns, [&]<int T>() {
        prepare_kernel<<<T, kGroups, 0, stream>>>(static_cast<const __nv_bfloat16*>(x.data), w.x,
                                                  w.factors, w.columns, every);
        scan_kernel<T><<<grid_of(tiles, 1, sms * kScanBlocks), kScanThreads, 0, stream>>>(
            static_cast<const uint4*>(screen.codes), static_cast<const uint4*>(screen.steps), w.x,
            w.factors, w.approx, w.tile_max, screen.rows, every);
        const std::size_t shared = static_cast<std::size_t>(tiles) * sizeof(float);
        allow_shared(threshold_kernel, shared);
        threshold_kernel<<<T, 1024, shared, stream>>>(w.tile_max, w.columns, w.count, tiles, every);
        const std::size_t staged = static_cast<std::size_t>(T) * kVectors * sizeof(uint4);
        allow_shared(select_kernel<T>, staged);
        select_kernel<T><<<grid_of(screen.rows, 256, sms * 8), kSelectThreads, staged, stream>>>(
            static_cast<const uint4*>(screen.weight), screen.margin,
            static_cast<const uint4*>(x.data), w.columns, w.approx, out, stride, screen.rows,
            w.count, w.rows, w.values, every);
    });
    CUDA_CHECK(cudaGetLastError());
}

std::size_t head_screen_exchange_bytes(std::int32_t rows) {
    return sizeof(Exchange) + static_cast<std::size_t>(rows) * kColumns * sizeof(float);
}

void head_screen_publish(const Tensor& selected, const void* workspace, std::int32_t k,
                         void* exchange, cudaStream_t stream) {
    require(is_dense(selected, DType::FP32) && workspace != nullptr && exchange != nullptr &&
                selected.ne[1] <= kColumns,
            "head_screen_publish", "the rows, their workspace and the exchange are required");
    const Workspace w =
        workspace_of(const_cast<void*>(workspace), selected.ne[0], k, selected.ne[1]);
    auto* e = static_cast<Exchange*>(exchange);
    publish_kernel<<<32, 256, 0, stream>>>(static_cast<const float*>(selected.data), w.count,
                                           w.rows, w.values, e, reinterpret_cast<float*>(e + 1),
                                           selected.numel(), selected.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

void head_screen_clear(float* out, std::int64_t stride, std::int32_t rows, std::int32_t columns,
                       cudaStream_t stream) {
    clear_kernel<<<grid_of(rows, 256, 1024), 256, 0, stream>>>(out, stride, rows, columns);
    CUDA_CHECK(cudaGetLastError());
}

void head_screen_merge(const void* exchange, float* out, std::int64_t stride, std::int32_t rows,
                       std::int32_t columns, cudaStream_t stream) {
    require(exchange != nullptr && out != nullptr && columns >= 1 && columns <= kColumns,
            "head_screen_merge", "the exchange and 1 to 8 columns are required");
    const auto* e = static_cast<const Exchange*>(exchange);
    merge_kernel<<<32, 256, 0, stream>>>(e, reinterpret_cast<const float*>(e + 1), out, stride,
                                         rows, columns);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
