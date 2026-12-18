// Implements: the per-chunk packets of the gated_delta_product chunked route (launch.h).
// One CTA per (chunk, head): exact Gram products of the raw BF16 K and Q rows on BF16 tensor cores
// (FP32 accumulation), the decay and norm factors in FP32, and the inverse of the unit lower
// triangular I + L by 16 x 16 diagonal blocks and their merge, as solve_tril.py of
// flash-linear-attention (MIT; vllm/third_party/flash_linear_attention/ops @ 16916ca of the
// reference fork), in FP32.
#include "ops/gated_delta_product/chunked/common.cuh"
#include "ops/gated_delta_product/chunked/launch.h"
#include "ops/gated_delta_product/recurrent.cuh"

#include "core/device.h" // CUDA_CHECK
#include "core/pdl.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail::gated_delta_product::chunked {
namespace {

constexpr int kPrepareThreads = 256;
constexpr int kWarps          = kPrepareThreads / 32;
constexpr int kStride         = kChunkSteps; // floats per row of the work matrices
constexpr int kBlock          = 16;
constexpr int kTasks          = kSolveBlocks + kReadBlocks; // m16n8 Gram tiles
constexpr int kTasksPerWarp   = (kTasks + kWarps - 1) / kWarps;

// The K and Q rows are dead once the Gram tiles are in registers; the work matrices reuse them.
struct PrepareShared {
    union {
        struct {
            __nv_bfloat16 k[kChunkSteps * kRowElements];
            __nv_bfloat16 q[kChunkTokens * kRowElements];
        } rows;

        struct {
            float lower[kChunkSteps * kStride];   // L (strictly lower part)
            float inverse[kChunkSteps * kStride]; // X = (I + L)^-1 (lower part)
            float read[kChunkTokens * kStride];   // M
        } work;
    };

    float product[2][kBlock * kBlock];
    float key_norm[kChunkSteps];
    float query_norm[kChunkTokens];
    float beta[kChunkSteps];
    float cumulative[kChunkTokens]; // G_tau, inclusive
};

static_assert(sizeof(PrepareShared) <= 25 * 1024, "four CTAs per SM");

// sum_j left[r][j] right[j][c] over a 16 x 16 block (row strides in floats).
__device__ __forceinline__ float block_dot(const float* left, int left_stride, const float* right,
                                           int right_stride, int r, int c) {
    float sum = 0.0F;
#pragma unroll
    for (int j = 0; j < kBlock; ++j) {
        sum = fmaf(left[r * left_stride + j], right[j * right_stride + c], sum);
    }
    return sum;
}

// Gram task: lower tile (m-tile, n-tile <= 2 m-tile + 1) of K K^T, or n-tile of Q K^T.
__device__ __forceinline__ void task_tile(int task, bool& query, int& tile, int& n) {
    query = task >= kSolveBlocks;
    tile  = 0;
    n     = task - kSolveBlocks;
    if (!query) {
        tile = task < 2 ? 0 : (task < 6 ? 1 : 2);
        n    = task - tile * (tile + 1);
    }
}

__device__ __forceinline__ uint2 half_fragment(float a0, float a1, float a2, float a3) {
    const __half2 lo = __floats2half2_rn(a0, a1);
    const __half2 hi = __floats2half2_rn(a2, a3);
    return make_uint2(*reinterpret_cast<const unsigned*>(&lo),
                      *reinterpret_cast<const unsigned*>(&hi));
}

__global__ __launch_bounds__(kPrepareThreads, 4) void prepare_kernel(Arguments args) {
    __shared__ __align__(128) PrepareShared sm;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int heads = args.heads;
    const int head  = static_cast<int>(blockIdx.x) % heads;
    const int chunk = args.begin + static_cast<int>(blockIdx.x) / heads;
    const int first = chunk * kChunkTokens;
    const int valid = min(kChunkTokens, args.tokens - first);

    // Raw K rows (s = 3 tau + j) and Q rows; rows past T are zero.
    for (int i = tid; i < kChunkSteps * kUnitsPerRow; i += kPrepareThreads) {
        const int row = i / kUnitsPerRow, unit = i % kUnitsPerRow;
        const int token = row / kHouseholder, j = row % kHouseholder;
        uint4 bits{0U, 0U, 0U, 0U};
        if (token < valid) {
            bits = *reinterpret_cast<const uint4*>(
                args.k +
                ((static_cast<std::int64_t>(first + token) * heads + head) * kHouseholder + j) *
                    kKeyDim +
                unit * 8);
        }
        *reinterpret_cast<uint4*>(sm.rows.k + row_index(row, unit * 8)) = bits;
    }
    for (int i = tid; i < kChunkTokens * kUnitsPerRow; i += kPrepareThreads) {
        const int row = i / kUnitsPerRow, unit = i % kUnitsPerRow;
        uint4 bits{0U, 0U, 0U, 0U};
        if (row < valid) {
            bits = *reinterpret_cast<const uint4*>(
                args.q + (static_cast<std::int64_t>(first + row) * heads + head) * kKeyDim +
                unit * 8);
        }
        *reinterpret_cast<uint4*>(sm.rows.q + row_index(row, unit * 8)) = bits;
    }
    // Gates: g = 0 and beta = 0 past T, so the tail neither decays nor updates.
    if (tid < kChunkTokens) {
        float cumulative = 0.0F;
        if (tid < valid) {
            cumulative = log_decay(
                __bfloat162float(args.a[static_cast<std::int64_t>(first + tid) * heads + head]),
                args.a_log[head], args.dt_bias[head]);
        }
#pragma unroll
        for (int offset = 1; offset < kChunkTokens; offset <<= 1) {
            const float previous = __shfl_up_sync(0xffffU, cumulative, offset, kChunkTokens);
            if (tid >= offset) { cumulative += previous; }
        }
        sm.cumulative[tid] = cumulative;
    } else if (tid >= 32 && tid < 32 + kChunkSteps) {
        const int s = tid - 32, token = s / kHouseholder, j = s % kHouseholder;
        sm.beta[s] = token < valid
                         ? sigmoid(__bfloat162float(
                               args.b[(static_cast<std::int64_t>(first + token) * heads + head) *
                                          kHouseholder +
                                      j]))
                         : 0.0F;
    }
    __syncthreads();

    // 1 / sqrt(||x||^2 + eps) of the 48 K rows and 16 Q rows (lane: 4 consecutive elements).
    for (int row = warp; row < kChunkSteps + kChunkTokens; row += kWarps) {
        const bool key          = row < kChunkSteps;
        const int r             = key ? row : row - kChunkSteps;
        const __nv_bfloat16* rp = key ? sm.rows.k : sm.rows.q;
        const uint2 bits =
            *reinterpret_cast<const uint2*>(rp + row_index(r, (lane >> 1) * 8) + (lane & 1) * 4);
        const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits.x));
        const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits.y));
        float squares   = 0.0F;
        squares         = fmaf(lo.x, lo.x, squares);
        squares         = fmaf(lo.y, lo.y, squares);
        squares         = fmaf(hi.x, hi.x, squares);
        squares         = fmaf(hi.y, hi.y, squares);
        squares         = warp_sum(squares);
        if (lane == 0) { (key ? sm.key_norm[r] : sm.query_norm[r]) = rsqrtf(squares + kNormEps); }
    }

    // Gram tiles over the 128 keys, kept in registers until the rows are dead.
    float acc[kTasksPerWarp][4] = {};
#pragma unroll
    for (int i = 0; i < kTasksPerWarp; ++i) {
        const int task = warp + i * kWarps;
        if (task < kTasks) {
            bool query;
            int tile, n;
            task_tile(task, query, tile, n);
            const __nv_bfloat16* rows = query ? sm.rows.q : sm.rows.k + tile * 16 * kRowElements;
#pragma unroll
            for (int kk = 0; kk < kKeyDim / 16; ++kk) {
                unsigned a[4], b[2];
                ldmatrix_x4(a[0], a[1], a[2], a[3],
                            smem_addr(rows + row_index((lane & 7) + ((lane >> 3) & 1) * 8,
                                                       kk * 16 + (lane >> 4) * 8)));
                ldmatrix_x2(b[0], b[1],
                            smem_addr(sm.rows.k + row_index(n * 8 + (lane & 7),
                                                            kk * 16 + ((lane >> 3) & 1) * 8)));
                mma_bf16(acc[i][0], acc[i][1], acc[i][2], acc[i][3], a[0], a[1], a[2], a[3], b[0],
                         b[1]);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kTasksPerWarp; ++i) {
        const int task = warp + i * kWarps;
        if (task < kTasks) {
            bool query;
            int tile, n;
            task_tile(task, query, tile, n);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = g + (e >> 1) * 8, c = n * 8 + 2 * t + (e & 1);
                const int ct = c / kHouseholder;
                if (!query) {
                    const int s = tile * 16 + r, st = s / kHouseholder;
                    // Only p < s: the decay ratio exp(G_s - G_p) never exceeds one.
                    sm.work.lower[s * kStride + c] =
                        c < s ? sm.beta[s] * sm.key_norm[s] * sm.key_norm[c] *
                                    expf(sm.cumulative[st] - sm.cumulative[ct]) * acc[i][e]
                              : 0.0F;
                } else {
                    sm.work.read[r * kStride + c] =
                        c <= kHouseholder * r + 2
                            ? expf(sm.cumulative[r] - sm.cumulative[ct]) * sm.query_norm[r] *
                                  kQueryScale * sm.key_norm[c] * acc[i][e]
                            : 0.0F;
                }
            }
        }
    }
    __syncthreads();

    // Diagonal blocks D_i = (I + L_ii)^-1 by forward substitution, one column per lane.
    float* X = sm.work.inverse;
    float* L = sm.work.lower;
    if (warp < 3 && lane < kBlock) {
        const int base = warp * kBlock;
        float x[kBlock];
#pragma unroll
        for (int r = 0; r < kBlock; ++r) {
            float value = r == lane ? 1.0F : 0.0F;
#pragma unroll
            for (int j = 0; j < r; ++j) {
                value = fmaf(-L[(base + r) * kStride + base + j], x[j], value);
            }
            x[r] = value;
        }
#pragma unroll
        for (int r = 0; r < kBlock; ++r) { X[(base + r) * kStride + base + lane] = x[r]; }
    }
    __syncthreads();
    // Off-diagonal blocks: X10 = -D1 L10 D0, X21 = -D2 L21 D1, X20 = -D2 (L20 D0 + L21 X10).
    const int r = tid / kBlock, c = tid % kBlock;
    sm.product[0][tid] = block_dot(L + 16 * kStride, kStride, X, kStride, r, c);
    sm.product[1][tid] =
        block_dot(L + 32 * kStride + 16, kStride, X + 16 * kStride + 16, kStride, r, c);
    __syncthreads();
    X[(16 + r) * kStride + c] =
        -block_dot(X + 16 * kStride + 16, kStride, sm.product[0], kBlock, r, c);
    X[(32 + r) * kStride + 16 + c] =
        -block_dot(X + 32 * kStride + 32, kStride, sm.product[1], kBlock, r, c);
    __syncthreads();
    sm.product[0][tid] = block_dot(L + 32 * kStride, kStride, X, kStride, r, c) +
                         block_dot(L + 32 * kStride + 16, kStride, X + 16 * kStride, kStride, r, c);
    __syncthreads();
    X[(32 + r) * kStride + c] =
        -block_dot(X + 32 * kStride + 32, kStride, sm.product[0], kBlock, r, c);
    __syncthreads();

    // The packet: X and M as FP16 A fragments, then the factors.
    Packet& packet = args.packets[static_cast<std::int64_t>(chunk) * heads + head];
    for (int i = tid; i < kTasks * 32; i += kPrepareThreads) {
        const int block = i / 32, l = i % 32, fg = l >> 2, ft = l & 3;
        if (block < kSolveBlocks) {
            const int tile         = block < 2 ? 0 : (block < 6 ? 1 : 2);
            const int kb           = block - tile * (tile + 1);
            const float* x         = X + (tile * 16 + fg) * kStride + kb * 8 + ft;
            packet.solve[block][l] = half_fragment(x[0], x[8 * kStride], x[4], x[8 * kStride + 4]);
        } else {
            const float* m = sm.work.read + fg * kStride + (block - kSolveBlocks) * 8 + ft;
            packet.read[block - kSolveBlocks][l] =
                half_fragment(m[0], m[8 * kStride], m[4], m[8 * kStride + 4]);
        }
    }
    const float last = sm.cumulative[kChunkTokens - 1];
    if (tid < kChunkSteps) {
        const float cumulative = sm.cumulative[tid / kHouseholder];
        packet.beta[tid]       = sm.beta[tid];
        packet.prediction[tid] = expf(cumulative) * sm.key_norm[tid];
        packet.update[tid]     = expf(last - cumulative) * sm.key_norm[tid];
    } else if (tid >= 64 && tid < 64 + kChunkTokens) {
        const int token       = tid - 64;
        packet.readout[token] = expf(sm.cumulative[token]) * sm.query_norm[token] * kQueryScale;
    } else if (tid == 96) {
        packet.decay = expf(last);
    }
    // Launched beside the previous piece's recurrence, the grid completes only after it: the next
    // recurrence, ordered after this grid, then follows both.
    if (blockIdx.x == gridDim.x - 1) { pdl::wait_for_dependencies(); }
}

} // namespace

void launch_prepare(const Arguments& args, bool dependent, cudaStream_t stream) {
    const unsigned blocks = static_cast<unsigned>((args.end - args.begin) * args.heads);
    if (dependent) {
        CUDA_CHECK(
            pdl::launch_dependent(pdl::LaunchConfig{dim3(blocks), dim3(kPrepareThreads), 0, stream},
                                  prepare_kernel, args));
        return;
    }
    prepare_kernel<<<blocks, kPrepareThreads, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail::gated_delta_product::chunked
