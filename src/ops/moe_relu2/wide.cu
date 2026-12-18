// Implements: include/ninfer/ops/moe_relu2.h (calls wider than kMoeSlotsMaxTokens tokens)
// The plan groups a pass's (token, position) columns by key (moe_bank_plan_kernel of
// src/ops/moe_bank/kernels.cu); passes with few columns per key run the group kernels of
// decode.cu, the others the tile kernels adapted from moe_bank's wide_tile on MXFP8 planes: a
// block owns one expert, kRows weight rows and one tile of up to kCols of the expert's columns,
// and streams per K step of 128 (one chunk of mxfp4_device.cuh: four scale groups) the raw codes,
// the scale words and the columns through a cp.async pipeline (Shape: tile width and depth). Warp
// w decodes the A fragments of rows 16w.. 16w + 15 in registers (mxfp4x8, exact) and multiplies
// them by every column of the tile in the K order of mxfp4_device.cuh: per column and row the same
// mma.m16n8k16 chains as the decode kernels (up: one chain over H; down: one chain per two chunks,
// the sixteen chains summed in order), so a column has the same h and o in every call. The
// columns are staged with their 16-byte pieces swizzled so that the lanes' B fragments load
// without bank conflicts. Up writes h = BF16(relu(16 tanh(a / 16))^2), down o = W2 h in FP32; the
// merge sums each token's positions in top-k order.
#include "ops/moe_relu2/launch.h"
#include "ops/moe_relu2/mxfp4_device.cuh"

#include "core/device.h" // CUDA_CHECK
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/launcher/kernel_attr_once.h"

#include <cstdint>
#include <type_traits>

namespace ninfer::ops::detail {
namespace {

using relu2::mma_bf16;
using relu2::mxfp4x8;
using relu2::relu2_bf16;
using relu2::scale_pair;

constexpr int kThreads    = 256;
constexpr int kRows       = 128; // weight rows per block, 16 per warp
constexpr int kStepK      = 128; // K per pipeline step: one chunk
constexpr int kCodeBytes  = kRows * kStepK / 2;
constexpr int kScaleBytes = kRows * kStepK / 32;
constexpr int kDotStride  = kRows + 1; // FP32 dots per staged column
static_assert(kThreads / 32 * 16 == kRows, "eight warps of 16 rows");
static_assert(kCodeBytes == 2 * 16 * kThreads, "two code pieces per thread");

// A tile shape: up to kCols columns, a kStages-deep pipeline. Calls with many columns per expert
// take 128-column tiles (the weights reused by more columns); calls with few take 16-column tiles
// in a deeper pipeline, two blocks per SM, so that more weight bytes are in flight.
template <int Cols, int Stages>
struct Shape {
    static constexpr int kCols       = Cols;
    static constexpr int kStages     = Stages;
    static constexpr int kColBytes   = kCols * kStepK * 2;
    static constexpr int kColPieces  = kColBytes / (16 * kThreads); // per thread and step
    static constexpr int kStageBytes = kCodeBytes + kScaleBytes + kColBytes;
    static constexpr int kShared     = kStages * kStageBytes;
    static_assert(kCols * kDotStride * 4 <= kShared, "the epilogue fits the pipeline");
    static_assert(kColPieces * 16 * kThreads == kColBytes, "whole column pieces per thread");
};

using WideShape   = Shape<128, 2>;
using NarrowShape = Shape<16, 3>;

// Average columns per key up to which a pass takes the group kernels (decode.cu), then
// NarrowShape; WideShape above.
constexpr int kGroupColumnsPerKey  = 4;
constexpr int kNarrowColumnsPerKey = 24;

// Slot of 16-byte piece i (elements 8i.. 8i + 7 of a step) of staged column c: lane (g, t) reads
// piece 4t + v of column 8n + g; the swizzle spreads the eight lanes of a quarter warp over the
// eight 16-byte bank groups (bit 1 flipped for t >= 2, bit 0 for odd columns).
__host__ __device__ constexpr int piece_slot(int c, int i) {
    return i ^ (((i >> 3) & 1) << 1) ^ (c & 1);
}

// The pass's plan: for each key b, its columns of [0, columns) in increasing order, at
// sorted[offsets[b] .. offsets[b + 1]) (offsets [keys + 1], then sorted). Block b counts the
// columns of lower keys (strided, coalesced), then writes its own columns in order over windows
// of kPlanThreads * kPlanPerThread ids held in registers.
constexpr int kPlanThreads   = 1024;
constexpr int kPlanPerThread = 8;

__global__ void __launch_bounds__(kPlanThreads)
    relu2_plan_kernel(Relu2Source source, const std::int32_t* __restrict__ ids, int columns,
                      int keys, std::int32_t* __restrict__ plan) {
    constexpr int kWarpsPerBlock = kPlanThreads / 32;
    __shared__ int s_sum[kWarpsPerBlock];
    __shared__ int s_scan[kWarpsPerBlock];
    const int b    = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(threadIdx.x);
    const int warp = t >> 5, lane = t & 31;
    int less = 0;
    for (int i = t; i < columns; i += kPlanThreads) {
        const int key = source.key_of(ids[i]);
        less += key >= 0 && key < b ? 1 : 0;
    }
    less = warp_sum(less);
    if (lane == 0) { s_sum[warp] = less; }
    __syncthreads();
    int before = 0;
    for (int w = 0; w < kWarpsPerBlock; ++w) { before += s_sum[w]; }
    if (t == 0) { plan[b] = before; }
    std::int32_t* sorted = plan + keys + 1;
    int written          = 0;
    for (int base = 0; base < columns; base += kPlanThreads * kPlanPerThread) {
        const int lo = base + t * kPlanPerThread;
        int hit[kPlanPerThread];
        int mine = 0;
#pragma unroll
        for (int j = 0; j < kPlanPerThread; ++j) {
            hit[j] = lo + j < columns && source.key_of(ids[lo + j]) == b ? 1 : 0;
            mine += hit[j];
        }
        int scan = mine;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(kFullWarpMask, scan, o);
            if (lane >= o) { scan += v; }
        }
        __syncthreads(); // the previous window's totals are read
        if (lane == 31) { s_scan[warp] = scan; }
        __syncthreads();
        int warp_before = 0, total = 0;
        for (int w = 0; w < kWarpsPerBlock; ++w) {
            warp_before += w < warp ? s_scan[w] : 0;
            total += s_scan[w];
        }
        int at = before + written + warp_before + scan - mine;
#pragma unroll
        for (int j = 0; j < kPlanPerThread; ++j) {
            if (hit[j] != 0) { sorted[at++] = lo + j; }
        }
        written += total;
    }
    if (t == 0 && b == keys - 1) { plan[keys] = before + written; }
}

// Calls f(std::integral_constant<int, n>) for n = tiles in [1, N].
template <int N, class F>
__device__ __forceinline__ void with_tiles(int tiles, F&& f) {
    if constexpr (N > 1) {
        if (tiles < N) {
            with_tiles<N - 1>(tiles, f);
            return;
        }
    }
    f(std::integral_constant<int, N>{});
}

// Up (kDown false): in = x [tokens][H] (column c is token c / top_k), out = h BF16 [columns][I].
// Down: in = h [columns][I], out = o FP32 [columns][H].
template <bool kDown, class S>
__global__ void __launch_bounds__(kThreads, S::kCols > 16 ? 1 : 2)
    relu2_wide_kernel(Relu2Source source, const std::uint16_t* __restrict__ in, int top_k, int keys,
                      const std::int32_t* __restrict__ plan, void* __restrict__ out) {
    constexpr int H = kRelu2Hidden, I = kRelu2Intermediate, K = kDown ? I : H;
    constexpr int kCols = S::kCols, kStages = S::kStages, kStageBytes = S::kStageBytes;
    extern __shared__ __align__(16) unsigned char s_raw[];
    __shared__ int s_cols[kCols];
    __shared__ int s_sums[kThreads / 32];
    __shared__ int s_tile[3]; // key, first column of the tile, valid columns
    const int t = static_cast<int>(threadIdx.x), warp = t >> 5, lane = t & 31;
    // This block's tile: the blockIdx.x-th of the keys' tiles in key order, the keys' tile counts
    // scanned kThreads at a time.
    {
        const int tile = static_cast<int>(blockIdx.x);
        if (t == 0) { s_tile[0] = -1; }
        int start = 0;
        for (int e0 = 0; e0 < keys; e0 += kThreads) {
            const int e     = e0 + t;
            const int count = e < keys ? plan[e + 1] - plan[e] : 0;
            const int tiles = (count + kCols - 1) / kCols;
            int end         = tiles;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int v = __shfl_up_sync(kFullWarpMask, end, o);
                if (lane >= o) { end += v; }
            }
            if (lane == 31) { s_sums[warp] = end; }
            __syncthreads();
            int total = start;
#pragma unroll
            for (int w = 0; w < kThreads / 32; ++w) {
                end += w < warp ? s_sums[w] : 0;
                total += s_sums[w];
            }
            end += start;
            if (tile >= end - tiles && tile < end) {
                s_tile[0] = e;
                s_tile[1] = (tile - end + tiles) * kCols;
                s_tile[2] = min(kCols, count - s_tile[1]);
            }
            start = total;
            __syncthreads();
            if (tile < start) { break; }
        }
    }
    const int key = s_tile[0];
    if (key < 0) { return; }
    const int col0 = s_tile[1], valid = s_tile[2];
    if (t < valid) { s_cols[t] = plan[keys + 1 + plan[key] + col0 + t]; }
    // A bank's key is its expert index; a pool's is the expert id, resident in slot_table[id].
    const std::int64_t index  = source.slot_table == nullptr ? key : source.slot_table[key];
    const int r0              = static_cast<int>(blockIdx.y) * kRows;
    const std::uint8_t* codes = (kDown ? source.down_codes + index * source.down_codes_stride
                                       : source.up_codes + index * source.up_codes_stride) +
                                static_cast<std::int64_t>(r0) * (K / 2);
    const std::uint8_t* scales = (kDown ? source.down_scales + index * source.down_scales_stride
                                        : source.up_scales + index * source.up_scales_stride) +
                                 static_cast<std::int64_t>(r0) * (K / 32);
    __syncthreads();
    // This thread's copies, the same at every step: two 16-byte pieces of code rows, (t < kRows)
    // the four scale words of row t, and kColPieces pieces of the valid columns.
    const std::uint8_t* code_src[2];
    int code_dst[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int piece = t + kThreads * j, r = piece >> 2, part = piece & 3;
        code_src[j] = codes + static_cast<std::int64_t>(r) * (K / 2) + part * 16;
        code_dst[j] = r * (kStepK / 2) + part * 16;
    }
    const std::uint8_t* scale_src =
        t < kRows ? scales + static_cast<std::int64_t>(t) * (K / 32) : nullptr;
    const std::uint16_t* col_src[S::kColPieces];
    int col_dst[S::kColPieces];
#pragma unroll
    for (int j = 0; j < S::kColPieces; ++j) {
        const int piece = t + kThreads * j, c = piece >> 4, i = piece & 15;
        const std::int64_t column =
            c < valid ? (kDown ? s_cols[c] : s_cols[c] / top_k) : std::int64_t{-1};
        col_src[j] = column >= 0 ? in + column * K + i * 8 : nullptr;
        col_dst[j] = c * (kStepK * 2) + piece_slot(c, i) * 16;
    }
    const auto stage = [&](int s) { return s_raw + s * kStageBytes; };
    const int steps  = K / kStepK;
    const auto issue = [&](int step) {
        unsigned char* base = stage(step % kStages);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            cp_async<16, Cache::cg>(base + code_dst[j], code_src[j] + step * (kStepK / 2));
        }
        if (scale_src != nullptr) {
            cp_async<4>(base + kCodeBytes + t * 4, scale_src + step * (kStepK / 32));
        }
#pragma unroll
        for (int j = 0; j < S::kColPieces; ++j) {
            if (col_src[j] != nullptr) {
                cp_async<16, Cache::cg>(base + kCodeBytes + kScaleBytes + col_dst[j],
                                        col_src[j] + step * kStepK);
            }
        }
    };
    const int g = lane >> 2, q = lane & 3;
    const int row_lo = warp * 16 + g, row_hi = row_lo + 8;
    // Lane (g, q)'s B piece of step pair v is 4q + (v ^ swizzle) of its column (c & 1 = g & 1).
    const int swizzle = ((q >> 1) << 1) ^ (g & 1);
    auto* s_dot       = reinterpret_cast<float*>(s_raw);
    // The K loop and the dots of the tile's first kTiles n8 column tiles (a predicated-off MMA
    // costs as much as an issued one, so the count is a template constant). Staged columns past
    // the last valid one are never copied: their dots are garbage and never stored. Down keeps the
    // chain of the current two chunks in acc and their ordered sum in total.
    const auto product = [&](auto tiles) {
        constexpr int kTiles   = decltype(tiles)::value;
        float acc[kTiles][4]   = {};
        float total[kTiles][4] = {};
#pragma unroll
        for (int step = 0; step < kStages - 1; ++step) {
            if (step < steps) { issue(step); }
            cp_commit();
        }
        for (int step = 0; step < steps; ++step) {
            cp_wait<kStages - 2>();
            __syncthreads(); // stage `step` landed; every warp is past the previous step
            if (step + kStages - 1 < steps) { issue(step + kStages - 1); }
            cp_commit();
            const unsigned char* base = stage(step % kStages);
            const auto* code_words    = reinterpret_cast<const uint4*>(base);
            const uint4 lo = code_words[row_lo * 4 + q], hi = code_words[row_hi * 4 + q];
            const std::uint32_t slo    = scale_pair(base[kCodeBytes + row_lo * 4 + q]);
            const std::uint32_t shi    = scale_pair(base[kCodeBytes + row_hi * 4 + q]);
            const std::uint32_t wlo[4] = {lo.x, lo.y, lo.z, lo.w};
            const std::uint32_t whi[4] = {hi.x, hi.y, hi.z, hi.w};
            const auto* cols = reinterpret_cast<const uint4*>(base + kCodeBytes + kScaleBytes);
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                std::uint32_t pl[4], ph[4];
                mxfp4x8(wlo[v], slo, pl);
                mxfp4x8(whi[v], shi, ph);
                const int piece = 4 * q + (v ^ swizzle);
#pragma unroll
                for (int n = 0; n < kTiles; ++n) {
                    const uint4 b = cols[(n * 8 + g) * (kStepK / 8) + piece];
                    mma_bf16(acc[n], pl[0], ph[0], pl[1], ph[1], b.x, b.y);
                    mma_bf16(acc[n], pl[2], ph[2], pl[3], ph[3], b.z, b.w);
                }
            }
            if constexpr (kDown) {
                if (step % 2 == 1) {
#pragma unroll
                    for (int n = 0; n < kTiles; ++n) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            total[n][e] = step == 1 ? acc[n][e] : total[n][e] + acc[n][e];
                            acc[n][e]   = 0.0F;
                        }
                    }
                }
            }
        }
        cp_wait<0>();
        __syncthreads(); // the stages are free for the epilogue
        // The dots go to shared memory (column-major tile), then one rolled pass per output.
#pragma unroll
        for (int n = 0; n < kTiles; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int c                                       = n * 8 + q * 2 + (e & 1);
                s_dot[c * kDotStride + (e < 2 ? row_lo : row_hi)] = kDown ? total[n][e] : acc[n][e];
            }
        }
    };
    with_tiles<kCols / 8>((valid + 7) / 8, product);
    __syncthreads();
#pragma unroll 1
    for (int i = t; i < valid * kRows; i += kThreads) {
        const int c = i / kRows, r = i % kRows;
        const float dot = s_dot[c * kDotStride + r];
        if constexpr (kDown) {
            static_cast<float*>(out)[static_cast<std::int64_t>(s_cols[c]) * H + r0 + r] = dot;
        } else {
            static_cast<std::uint16_t*>(out)[static_cast<std::int64_t>(s_cols[c]) * I + r0 + r] =
                relu2_bf16(dot);
        }
    }
}

// The ordered sum of the columns' o per token: positions in the source in top-k order, from +0.
__global__ void __launch_bounds__(256)
    relu2_merge_kernel(Relu2Source source, const float* __restrict__ o,
                       const std::int32_t* __restrict__ ids, const float* __restrict__ weights,
                       int top_k, bool accumulate, float* __restrict__ out) {
    const int token = static_cast<int>(blockIdx.x);
    for (int row = static_cast<int>(threadIdx.x); row < kRelu2Hidden; row += blockDim.x) {
        float sum = 0.0F;
        for (int j = 0; j < top_k; ++j) {
            const int column = token * top_k + j;
            if (source.index_of(ids[column]) < 0) { continue; }
            sum += __fmul_rn(weights[column],
                             o[static_cast<std::int64_t>(column) * kRelu2Hidden + row]);
        }
        float* p = out + static_cast<std::int64_t>(token) * kRelu2Hidden + row;
        *p       = accumulate ? *p + sum : sum;
    }
}

template <bool kDown, class S>
void launch_wide(const Relu2Source& source, const std::uint16_t* in, int top_k, int keys,
                 int columns, const std::int32_t* plan, void* out, cudaStream_t stream) {
    static FuncAttrPerDevice attr;
    attr.ensure(relu2_wide_kernel<kDown, S>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                S::kShared);
    // At most one partial tile per key beyond the full ones.
    const dim3 grid(static_cast<unsigned>((columns + S::kCols - 1) / S::kCols + keys),
                    (kDown ? kRelu2Hidden : kRelu2Intermediate) / kRows);
    relu2_wide_kernel<kDown, S>
        <<<grid, kThreads, S::kShared, stream>>>(source, in, top_k, keys, plan, out);
    CUDA_CHECK(cudaGetLastError());
}

template <class S>
void launch_tiles(const Relu2Source& source, int keys, const std::uint16_t* x, int top_k,
                  int columns, const Relu2WideWork& work, cudaStream_t stream) {
    launch_wide<false, S>(source, x, top_k, keys, columns, work.plan, work.hidden, stream);
    launch_wide<true, S>(source, work.hidden, top_k, keys, columns, work.plan, work.o, stream);
}

} // namespace

namespace {

std::size_t sorted_bytes(int keys, int columns) {
    return (static_cast<std::size_t>(keys + 1 + columns) * sizeof(std::int32_t) + 15) / 16 * 16;
}

} // namespace

std::size_t relu2_plan_bytes(int keys, int columns) {
    return sorted_bytes(keys, columns) + relu2_groups_bytes(columns);
}

void relu2_wide_launch(const Relu2Source& source, int keys, const std::uint16_t* x,
                       const std::int32_t* ids, const float* weights, int tokens, int top_k,
                       bool accumulate, const Relu2WideWork& work, float* out,
                       cudaStream_t stream) {
    const int columns = tokens * top_k;
    relu2_plan_kernel<<<static_cast<unsigned>(keys), kPlanThreads, 0, stream>>>(
        source, ids, columns, keys, work.plan);
    CUDA_CHECK(cudaGetLastError());
    if (columns <= kGroupColumnsPerKey * keys) {
        relu2_group_launch(source, keys, x, top_k, columns, work.plan,
                           reinterpret_cast<std::uint8_t*>(work.plan) + sorted_bytes(keys, columns),
                           work.hidden, work.o, stream);
    } else if (columns <= kNarrowColumnsPerKey * keys) {
        launch_tiles<NarrowShape>(source, keys, x, top_k, columns, work, stream);
    } else {
        launch_tiles<WideShape>(source, keys, x, top_k, columns, work, stream);
    }
    relu2_merge_kernel<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
        source, work.o, ids, weights, top_k, accumulate, out);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
