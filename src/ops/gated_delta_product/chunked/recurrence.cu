// Implements: the sequential part of the gated_delta_product chunked route and its launch
// (launch.h). A CTA carries a stripe of 8 NT values of one head through every chunk with the FP32
// state S^T [128 keys, 8 NT values] in MMA accumulators; warp w owns n-tile n = w / 4 and role
// r = (w + n) % 4 (so that the roles spread over the four schedulers), and in the update the keys
// [32 r, 32 r + 32). Per chunk:
//   1. the state is published to shared memory in BF16;
//   2. role r < 3 forms P = K[16r..] S^T over all keys (raw BF16 K exact) and the residual
//      beta (V - diag(Gamma r) P); role 3 forms Q S^T for the readout;
//   3. roles 0-2 solve U = X (beta R) for their 16 sub-steps (TF32), role 3 taking half of the
//      last 16;
//   4. every warp updates its keys, S^T <- Gamma_last S^T + K^T diag(w) U, with U as BF16 hi + lo
//      (S + K^T U to ~2^-17: the state accumulates every rounding of U), and role 3 writes
//      out = diag(readout) Q S^T + M U (TF32).
// Each MMA of an n-tile reads only that n-tile's values in a fixed order, so the stripe width does
// not change the bits. One launch covers the chunks [args.begin, args.end) of a piece (launch.h).
#include "ops/gated_delta_product/chunked/common.cuh"
#include "ops/gated_delta_product/chunked/launch.h"
#include "ops/gated_delta_product/recurrent.cuh"

#include "core/device.h" // CUDA_CHECK
#include "core/pdl.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/launcher/kernel_attr_once.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail::gated_delta_product::chunked {
namespace {

constexpr int kResidualStride = 52; // [value][sub-step] FP32 rows, conflict-free both ways
constexpr int kDeltaStride    = 56; // [value][sub-step] FP32 rows, conflict-free float2 reads
constexpr int kTailStride     = 24; // [value][last 16 sub-steps], the second half of their solve

inline constexpr int kStages = 3;

template <int NT>
struct RecurrenceShared {
    struct alignas(256) Stage {
        __nv_bfloat16 k[kChunkSteps * kRowElements];
        __nv_bfloat16 q[kChunkTokens * kRowElements];
        __nv_bfloat16 v[kChunkSteps * 8 * NT]; // [sub-step][stripe value]
        Packet packet;
    } stage[kStages];

    __nv_bfloat16 snapshot[8 * NT * kRowElements]; // [stripe value][key]
    float residual[8 * NT * kResidualStride];
    float delta[8 * NT * kDeltaStride];
    float tail[8 * NT * kTailStride];
};

// TF32 bits of an FP16 A fragment (exact).
__device__ __forceinline__ void widen_fragment(uint2 bits, unsigned (&a)[4]) {
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&bits.x));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&bits.y));
    a[0]            = __float_as_uint(lo.x);
    a[1]            = __float_as_uint(lo.y);
    a[2]            = __float_as_uint(hi.x);
    a[3]            = __float_as_uint(hi.y);
}

template <int NT>
__device__ __forceinline__ void load_stage(typename RecurrenceShared<NT>::Stage& stage,
                                           const Arguments& args, int head, int value_base,
                                           int chunk, int tid) {
    constexpr int threads = 128 * NT;
    const int heads       = args.heads;
    const int first       = chunk * kChunkTokens;
    const int valid       = min(kChunkTokens, args.tokens - first);
    for (int i = tid; i < kChunkSteps * kUnitsPerRow; i += threads) {
        const int row = i / kUnitsPerRow, unit = i % kUnitsPerRow;
        const int token = row / kHouseholder, j = row % kHouseholder;
        const bool ok = token < valid;
        const __nv_bfloat16* src =
            args.k +
            ((static_cast<std::int64_t>(first + (ok ? token : 0)) * heads + head) * kHouseholder +
             j) *
                kKeyDim +
            unit * 8;
        cp_async_zfill<16, Cache::cg>(stage.k + row_index(row, unit * 8), src, ok ? 16 : 0);
    }
    for (int i = tid; i < kChunkTokens * kUnitsPerRow; i += threads) {
        const int row = i / kUnitsPerRow, unit = i % kUnitsPerRow;
        const bool ok = row < valid;
        const __nv_bfloat16* src =
            args.q + (static_cast<std::int64_t>(first + (ok ? row : 0)) * heads + head) * kKeyDim +
            unit * 8;
        cp_async_zfill<16, Cache::cg>(stage.q + row_index(row, unit * 8), src, ok ? 16 : 0);
    }
    for (int i = tid; i < kChunkSteps * NT; i += threads) {
        const int row = i / NT, unit = i % NT;
        const int token = row / kHouseholder, j = row % kHouseholder;
        const bool ok = token < valid;
        const __nv_bfloat16* src =
            args.v +
            ((static_cast<std::int64_t>(first + (ok ? token : 0)) * heads + head) * kHouseholder +
             j) *
                kValueDim +
            value_base + unit * 8;
        cp_async_zfill<16, Cache::cg>(stage.v + row * 8 * NT + unit * 8, src, ok ? 16 : 0);
    }
    const auto* packet = reinterpret_cast<const uint4*>(
        args.packets + static_cast<std::int64_t>(chunk) * heads + head);
    auto* destination = reinterpret_cast<uint4*>(&stage.packet);
    for (int i = tid; i < static_cast<int>(sizeof(Packet) / 16); i += threads) {
        cp_async<16, Cache::cg>(destination + i, packet + i);
    }
}

template <int NT>
__global__ __launch_bounds__(128 * NT, 1) void recurrence_kernel(Arguments args) {
    constexpr int stages = kStages;
    extern __shared__ __align__(256) unsigned char backing[];
    auto& sm      = *reinterpret_cast<RecurrenceShared<NT>*>(backing);
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int n = warp >> 2, role = (warp + n) & 3;
    const int head       = static_cast<int>(blockIdx.x) / (8 / NT);
    const int value_base = static_cast<int>(blockIdx.x) % (8 / NT) * 8 * NT;
    const int heads      = args.heads;
    const int begin = args.begin, end = args.end;
    const int v0 = n * 8 + 2 * t; // stripe value of accumulator columns 0 and 1
    // The next piece's packets may start beside this grid (launch.h).
    pdl::trigger_dependents();

    // state[i] = S^T over keys [16 (2 role + i), +16) and values value_base + v0 + {0, 1}.
    const std::int64_t head_state = static_cast<std::int64_t>(head) * kValueDim * kKeyDim;
    float state[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int key = 16 * (2 * role + i) + g;
        const float* column =
            args.state_in + head_state + static_cast<std::int64_t>(value_base + v0) * kKeyDim + key;
        state[i][0] = column[0];
        state[i][1] = column[kKeyDim];
        state[i][2] = column[8];
        state[i][3] = column[kKeyDim + 8];
    }

#pragma unroll
    for (int c = 0; c < stages - 1; ++c) {
        if (begin + c < end) {
            load_stage<NT>(sm.stage[c], args, head, value_base, begin + c, tid);
        }
        cp_commit();
    }

    for (int chunk = begin; chunk < end; ++chunk) {
        const int next = chunk + stages - 1;
        cp_wait<stages - 2>();

        // 1. Snapshot: S in BF16, rows = stripe values, transposed in registers.
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int key = 16 * (2 * role + i);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const unsigned bits = pack_bf16x2(state[i][2 * half], state[i][2 * half + 1]);
                *reinterpret_cast<unsigned*>(sm.snapshot +
                                             row_index(n * 8 + g, key + half * 8 + 2 * t)) =
                    transpose_8x8(bits);
            }
        }
        __syncthreads();
        const auto& stage    = sm.stage[(chunk - begin) % stages];
        const Packet& packet = stage.packet;

        // 2. P = K S^T (roles 0-2) or Q S^T (role 3) for this warp's 16 rows and n-tile; the copies
        //    of chunk `next` are issued while the products are in flight.
        float acc2[2][4] = {{0.0F, 0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.0F, 0.0F}};
        {
            const __nv_bfloat16* rows = role < 3 ? stage.k + role * 16 * kRowElements : stage.q;
#pragma unroll
            for (int kk = 0; kk < kKeyDim / 16; kk += 2) {
                unsigned b[4];
                ldmatrix_x4(b[0], b[1], b[2], b[3],
                            smem_addr(sm.snapshot +
                                      row_index(n * 8 + (lane & 7), kk * 16 + (lane >> 3) * 8)));
#pragma unroll
                for (int h2 = 0; h2 < 2; ++h2) {
                    unsigned a[4];
                    ldmatrix_x4(a[0], a[1], a[2], a[3],
                                smem_addr(rows + row_index((lane & 7) + ((lane >> 3) & 1) * 8,
                                                           (kk + h2) * 16 + (lane >> 4) * 8)));
                    mma_bf16(acc2[h2][0], acc2[h2][1], acc2[h2][2], acc2[h2][3], a[0], a[1], a[2],
                             a[3], b[2 * h2], b[2 * h2 + 1]);
                }
            }
        }
        if (next < end) {
            load_stage<NT>(sm.stage[(next - begin) % stages], args, head, value_base, next, tid);
        }
        cp_commit();
        float product[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { product[i] = acc2[0][i] + acc2[1][i]; }
        if (role < 3) {
            const int s0    = role * 16 + g;
            const float2 va = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(stage.v + s0 * 8 * NT + v0));
            const float2 vb = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(stage.v + (s0 + 8) * 8 * NT + v0));
            const float pa = packet.prediction[s0], pb = packet.prediction[s0 + 8];
            const float ba = packet.beta[s0], bb = packet.beta[s0 + 8];
            float* residual               = sm.residual + v0 * kResidualStride + s0;
            residual[0]                   = ba * fmaf(-pa, product[0], va.x);
            residual[kResidualStride]     = ba * fmaf(-pa, product[1], va.y);
            residual[8]                   = bb * fmaf(-pb, product[2], vb.x);
            residual[kResidualStride + 8] = bb * fmaf(-pb, product[3], vb.y);
        }
        __syncthreads();

        // 3. U = X (beta R), TF32: role r < 2 its 16 sub-steps (k8 blocks kb <= 2 r + 1); the last
        // 16
        //    split between role 2 (kb 0-2, into delta) and role 3 (kb 3-5, into the tail buffer).
        {
            const int tile         = role < 3 ? role : 2;
            const int first        = role == 3 ? 3 : 0;
            const int last         = role >= 2 ? first + 2 : 2 * role + 1;
            float acc[2][4]        = {{0.0F, 0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.0F, 0.0F}};
            const uint2* fragments = packet.solve[tile * (tile + 1)];
            const float* residual  = sm.residual + (n * 8 + g) * kResidualStride + t;
#pragma unroll
            for (int kb = 0; kb < 6; ++kb) {
                if (kb >= first && kb <= last) {
                    unsigned a[4];
                    widen_fragment(fragments[kb * 32 + lane], a);
                    mma_tf32_bits(acc[kb & 1][0], acc[kb & 1][1], acc[kb & 1][2], acc[kb & 1][3],
                                  a[0], a[1], a[2], a[3], tf32_bits(residual[kb * 8]),
                                  tf32_bits(residual[kb * 8 + 4]));
                }
            }
            const int stride  = role == 3 ? kTailStride : kDeltaStride;
            float* delta      = role == 3 ? sm.tail + v0 * kTailStride + g
                                          : sm.delta + v0 * kDeltaStride + tile * 16 + g;
            delta[0]          = acc[0][0] + acc[1][0];
            delta[stride]     = acc[0][1] + acc[1][1];
            delta[8]          = acc[0][2] + acc[1][2];
            delta[stride + 8] = acc[0][3] + acc[1][3];
        }
        float2 weight[3][2];
#pragma unroll
        for (int kb = 0; kb < 3; ++kb) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                weight[kb][half] =
                    *reinterpret_cast<const float2*>(packet.update + kb * 16 + half * 8 + 2 * t);
            }
        }
        __syncthreads();

        // 4. Update: S^T <- Gamma_last S^T + K^T (w U), U as BF16 hi + lo B fragments.
        {
            unsigned bh[3][2], bl[3][2];
            const float* delta = sm.delta + (n * 8 + g) * kDeltaStride + 2 * t;
            const float* tail  = sm.tail + (n * 8 + g) * kTailStride + 2 * t;
#pragma unroll
            for (int kb = 0; kb < 3; ++kb) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    float2 d = *reinterpret_cast<const float2*>(delta + kb * 16 + half * 8);
                    if (kb == 2) {
                        const float2 e = *reinterpret_cast<const float2*>(tail + half * 8);
                        d.x += e.x;
                        d.y += e.y;
                    }
                    const float2 w = weight[kb][half];
                    split_bf16x2(d.x * w.x, d.y * w.y, bh[kb][half], bl[kb][half]);
                }
            }
            const float decay = packet.decay;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int key = 16 * (2 * role + i);
                float u[2][4] = {{0.0F, 0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.0F, 0.0F}};
#pragma unroll
                for (int kb = 0; kb < 3; ++kb) {
                    unsigned a[4];
                    ldmatrix_x4_t(
                        a[0], a[1], a[2], a[3],
                        smem_addr(stage.k + row_index(kb * 16 + (lane & 7) + (lane >> 4) * 8,
                                                      key + ((lane >> 3) & 1) * 8)));
                    mma_bf16(u[0][0], u[0][1], u[0][2], u[0][3], a[0], a[1], a[2], a[3], bh[kb][0],
                             bh[kb][1]);
                    mma_bf16(u[1][0], u[1][1], u[1][2], u[1][3], a[0], a[1], a[2], a[3], bl[kb][0],
                             bl[kb][1]);
                }
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    state[i][e] = fmaf(decay, state[i][e], u[0][e] + u[1][e]);
                }
            }
        }
        if (role == 3) {
            const float ra = packet.readout[g], rb = packet.readout[g + 8];
            float acc[2][4] = {{ra * product[0], ra * product[1], rb * product[2], rb * product[3]},
                               {0.0F, 0.0F, 0.0F, 0.0F}};
            const float* delta = sm.delta + (n * 8 + g) * kDeltaStride + t;
            const float* tail  = sm.tail + (n * 8 + g) * kTailStride + t;
#pragma unroll
            for (int kb = 0; kb < kReadBlocks; ++kb) {
                float b0 = delta[kb * 8], b1 = delta[kb * 8 + 4];
                if (kb >= 4) {
                    b0 += tail[(kb - 4) * 8];
                    b1 += tail[(kb - 4) * 8 + 4];
                }
                unsigned a[4];
                widen_fragment(packet.read[kb][lane], a);
                mma_tf32_bits(acc[kb & 1][0], acc[kb & 1][1], acc[kb & 1][2], acc[kb & 1][3], a[0],
                              a[1], a[2], a[3], tf32_bits(b0), tf32_bits(b1));
            }
            const int token    = chunk * kChunkTokens + g;
            __nv_bfloat16* out = args.out +
                                 (static_cast<std::int64_t>(token) * heads + head) * kValueDim +
                                 value_base + v0;
            if (token < args.tokens) {
                *reinterpret_cast<__nv_bfloat162*>(out) =
                    __floats2bfloat162_rn(acc[0][0] + acc[1][0], acc[0][1] + acc[1][1]);
            }
            if (token + 8 < args.tokens) {
                *reinterpret_cast<__nv_bfloat162*>(out + 8 * static_cast<std::int64_t>(heads) *
                                                             kValueDim) =
                    __floats2bfloat162_rn(acc[0][2] + acc[1][2], acc[0][3] + acc[1][3]);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int key = 16 * (2 * role + i) + g;
        float* column = args.state_out + head_state +
                        static_cast<std::int64_t>(value_base + v0) * kKeyDim + key;
        column[0]           = state[i][0];
        column[kKeyDim]     = state[i][1];
        column[8]           = state[i][2];
        column[kKeyDim + 8] = state[i][3];
    }
}

template <int NT>
void launch_recurrence(const Arguments& args, cudaStream_t stream) {
    constexpr int shared_bytes = sizeof(RecurrenceShared<NT>);
    static FuncAttrPerDevice attribute;
    attribute.ensure(recurrence_kernel<NT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                     shared_bytes);
    recurrence_kernel<NT>
        <<<static_cast<unsigned>(args.heads * (8 / NT)), 128 * NT, shared_bytes, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

// Pieces: the packets of a piece run on the SMs the previous recurrence leaves free, so they pay
// only with enough of those; a piece keeps at least kPieceChunks chunks.
constexpr int kPieceSpareSms = 16;
constexpr int kPieceChunks   = 64; // H = 12, T = 4096 (PERF=1): 1/2/4/8 pieces 416/375/360/371 us
constexpr int kMaxPieces     = 8;

int forced_route      = 0;
int forced_value_tile = 0;
int forced_pieces     = 0;

} // namespace

bool takes_route(std::int32_t tokens) noexcept {
    if (forced_route == 1) { return true; }
    if (forced_route == 2) { return false; }
    return tokens >= kMinTokens;
}

std::size_t workspace_bytes(std::int32_t heads, std::int32_t max_tokens) noexcept {
    if (!takes_route(max_tokens)) { return 0; }
    return sizeof(Packet) * static_cast<std::size_t>(heads) *
           static_cast<std::size_t>(chunk_count(max_tokens));
}

void launch(const Arguments& args, DeviceExecutionView execution) {
    const cudaStream_t stream = execution.stream;
    const int chunks          = chunk_count(args.tokens);
    // Narrow stripes while one CTA per SM covers every stripe of the call, else wide ones.
    int tile = args.heads * 4 <= execution.multiprocessor_count ? 2 : 4;
    if (forced_value_tile == 2 || forced_value_tile == 4) { tile = forced_value_tile; }
    // A recurrence CTA fills its SM's shared memory: the SMs beyond the recurrence's are free for
    // the next piece's packets.
    const int spare = execution.multiprocessor_count - args.heads * (8 / tile);
    int pieces = spare >= kPieceSpareSms ? std::clamp(chunks / kPieceChunks, 1, kMaxPieces) : 1;
    if (forced_pieces > 0) { pieces = std::min(forced_pieces, chunks); }
    Arguments piece = args;
    for (int i = 0; i < pieces; ++i) {
        piece.begin = static_cast<int>(static_cast<std::int64_t>(chunks) * i / pieces);
        piece.end   = static_cast<int>(static_cast<std::int64_t>(chunks) * (i + 1) / pieces);
        // Later pieces continue from the state the previous one published.
        piece.state_in = i == 0 ? args.state_in : args.state_out;
        launch_prepare(piece, i > 0, stream);
        if (tile == 2) {
            launch_recurrence<2>(piece, stream);
        } else {
            launch_recurrence<4>(piece, stream);
        }
    }
}

void force_route_for_test(int route) noexcept { forced_route = route; }

void force_value_tile_for_test(int n_tiles) noexcept { forced_value_tile = n_tiles; }

void force_pieces_for_test(int pieces) noexcept { forced_pieces = pieces; }

} // namespace ninfer::ops::detail::gated_delta_product::chunked
