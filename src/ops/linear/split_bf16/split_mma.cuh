#pragma once

// Tensor-core linear over the split planes of a BF16 matrix (split_linear.h).
//
// A block owns 48 rows and up to kParts parts of kBlockTokens tokens, and walks K in tiles of 256.
// A K tile of the rows goes through shared memory as BF16 words and serves the parts one after the
// other, while the tokens of the part after the next are copied to the second of two buffers and
// the bytes of the rows' next 512 weights are in flight from DRAM to registers. The products are
// those of the BF16 tensor-core route: 16 values of K each, in increasing K, over FP32
// accumulators, one BF16 rounding.

#include "ops/common/split_bf16.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/bf16/bf16_mma_common.cuh"

namespace ninfer::ops::detail {

template <int PartTokens, int Parts>
struct SplitMmaSchedule {
    static constexpr int kBlockRows   = 48;
    static constexpr int kBlockTokens = PartTokens; // of a part
    static constexpr int kBlockK      = 256;
    static constexpr int kParts       = Parts;
    static constexpr int kWarpsRows   = 3;
    static constexpr int kWarpsTokens = 4;
    static constexpr int kWarps       = kWarpsRows * kWarpsTokens;
    static constexpr int kThreads     = kWarps * kWarpSize;
    static constexpr int kWarpRows    = kBlockRows / kWarpsRows;
    static constexpr int kWarpTokens  = kBlockTokens / kWarpsTokens;
    static constexpr int kMmaRows     = kWarpRows / 16;
    static constexpr int kMmaTokens   = kWarpTokens / 8;
    static constexpr int kLoadedRows  = kBlockRows / kWarps; // whose bytes a warp loads
    // BF16 words of the rows' K tile and of one of the tokens' two buffers.
    static constexpr int kRowWords   = kBlockRows * kBlockK;
    static constexpr int kTokenWords = kBlockTokens * kBlockK;
    static constexpr int kSharedBytes =
        (kRowWords + 2 * kTokenWords) * 2 + kBlockRows * static_cast<int>(sizeof(SplitBf16Row));
    static constexpr auto kFragmentPipeline = Bf16MmaFragmentPipeline::PingPong;
    static constexpr auto kSwizzle          = Bf16MmaSwizzle::Xor64;
};

// The words of the 8 weights a lane holds of a K tile. `position` is that of the first.
__device__ __forceinline__ uint4 split_words(const split_bf16::LaneBytes<8>& bytes,
                                             const SplitBf16Row& record,
                                             const std::uint32_t* exceptions, int position) {
    float weights[8];
    unsigned words[8];
    split_bf16::decode(bytes, weights);
#pragma unroll
    for (int j = 0; j < 8; ++j) { words[j] = __float_as_uint(weights[j] * record.scale) >> 16; }
    if (split_bf16::has_escapes(bytes)) {
        split_bf16::for_escapes(bytes, exceptions + record.exceptions, position,
                                [&](int j, unsigned word) { words[j] = word; });
    }
    return {words[0] | words[1] << 16, words[2] | words[3] << 16, words[4] | words[5] << 16,
            words[6] | words[7] << 16};
}

// The rows of the matrix are a multiple of kBlockRows.
template <class Schedule, int K>
__global__ void __launch_bounds__(Schedule::kThreads, 1)
    split_mma_kernel(SplitBf16 weight, const uint4* __restrict__ x, LinearBf16Output out,
                     int tokens, int block_parts) {
    static_assert(K % Schedule::kBlockK == 0);
    constexpr int kTiles = K / Schedule::kBlockK, kSteps = (kTiles + 1) / 2;
    constexpr int kWholeSteps = kTiles / 2; // the other is a half step
    constexpr int kRows       = Schedule::kLoadedRows;
    constexpr int kStep       = split_bf16::kStep;
    extern __shared__ __align__(16) unsigned char scratch[];
    auto* a_tile   = reinterpret_cast<__nv_bfloat16*>(scratch);
    auto* b_tiles  = a_tile + Schedule::kRowWords;
    auto* records  = reinterpret_cast<SplitBf16Row*>(b_tiles + 2 * Schedule::kTokenWords);
    const int lane = threadIdx.x % kWarpSize, warp = threadIdx.x / kWarpSize;
    const int block_tokens = block_parts * Schedule::kBlockTokens;
    const int token_tiles  = (tokens + block_tokens - 1) / block_tokens;
    const int row_begin    = blockIdx.x / token_tiles * Schedule::kBlockRows;
    const int token_begin  = blockIdx.x % token_tiles * block_tokens;
    const int parts        = min(block_parts, (tokens - token_begin + Schedule::kBlockTokens - 1) /
                                                  Schedule::kBlockTokens);
    const int turns        = kTiles * parts; // of a part's products over a K tile
    const auto place       = [&](__nv_bfloat16* tile, int line) {
        return reinterpret_cast<uint4*>(
            &tile[line * Schedule::kBlockK + bf16_mma_shared_col<Schedule>(line, 8 * lane)]);
    };

    // The rows' bytes. A half step takes the first half of the registers.
    split_bf16::LaneBytes<16> next[kRows];
    const split_bf16::LanePointers at =
        split_bf16::lane_pointers(weight, row_begin + warp * kRows, lane);
    const auto load_rows = [&](int step) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const std::uint8_t* const high = at.high + r * K + kStep * step;
            const std::uint8_t* const low  = at.low + r * (K / 2) + kStep / 2 * step;
            if (kWholeSteps == kSteps || step < kWholeSteps) {
                split_bf16::load_lane(high, low, next[r]);
            } else {
                split_bf16::LaneBytes<8> half;
                split_bf16::load_lane(high - 8 * lane, low - 4 * lane, half);
                next[r].high[0] = half.high[0];
                next[r].high[1] = half.high[1];
                next[r].low[0]  = half.low[0];
            }
        }
    };
    // Tokens past the last one read as zero.
    const auto copy_tokens = [&](int turn) {
        __nv_bfloat16* const to = b_tiles + turn % 2 * Schedule::kTokenWords;
        const int first         = token_begin + turn % parts * Schedule::kBlockTokens;
#pragma unroll
        for (int t = 0; t < (Schedule::kBlockTokens + Schedule::kWarps - 1) / Schedule::kWarps;
             ++t) {
            const int line   = t * Schedule::kWarps + warp;
            const bool live  = first + line < tokens;
            const int column = live ? first + line : 0;
            if (line < Schedule::kBlockTokens) {
                cp_async_zfill<16, Cache::cg>(place(to, line),
                                              x + static_cast<std::ptrdiff_t>(column) * (K / 8) +
                                                  kWarpSize * (turn / parts) + lane,
                                              live ? 16 : 0);
            }
        }
        cp_commit();
    };

    load_rows(0);
    copy_tokens(0);
    copy_tokens(1);
    if (lane < kRows) {
        records[warp * kRows + lane] = weight.rows[row_begin + warp * kRows + lane];
    }
    cp_wait<1>();
    __syncwarp();

    float accum[Schedule::kParts][Schedule::kMmaRows][Schedule::kMmaTokens][4] = {};
    int turn                                                                   = 0;
#pragma unroll 1
    for (int step = 0; step < kSteps; ++step) {
        split_bf16::LaneBytes<16> bytes[kRows];
#pragma unroll
        for (int r = 0; r < kRows; ++r) { bytes[r] = next[r]; }
        if (step + 1 < kSteps) { load_rows(step + 1); }
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            if (kWholeSteps != kSteps && 2 * step + f == kTiles) { break; }
            const int position =
                kStep * step +
                (kWholeSteps == kSteps || step < kWholeSteps ? 16 * lane + 8 * f : 8 * lane);
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                const int line = warp * kRows + r;
                const split_bf16::LaneBytes<8> half{
                    {bytes[r].high[2 * f], bytes[r].high[2 * f + 1]}, {bytes[r].low[f]}};
                *place(a_tile, line) =
                    split_words(half, records[line], weight.exceptions, position);
            }
            __syncthreads();
#pragma unroll
            for (int part = 0; part < Schedule::kParts; ++part) {
                if (part >= parts) { break; }
                bf16_mma_compute_stage<Schedule>(a_tile, b_tiles + turn % 2 * Schedule::kTokenWords,
                                                 accum[part], warp, lane);
                cp_wait<0>(); // the next turn's tokens
                __syncthreads();
                if (turn + 2 < turns) { copy_tokens(turn + 2); }
                ++turn;
            }
        }
    }
#pragma unroll
    for (int part = 0; part < Schedule::kParts; ++part) {
        if (part >= parts) { break; }
        bf16_finish_mma_tile<Schedule, false>(
            out, LinearIdentityEpilogue{}, scratch, accum[part], row_begin,
            token_begin + part * Schedule::kBlockTokens, weight.n, tokens, warp, lane);
    }
}

// `parts` of the tokens a block takes, at most kParts.
template <class Schedule, int K>
void launch_split_mma(const SplitBf16& weight, const uint4* x, LinearBf16Output out, int tokens,
                      int parts, cudaStream_t stream) {
    constexpr auto kKernel = split_mma_kernel<Schedule, K>;
    const int row_tiles    = weight.n / Schedule::kBlockRows;
    const int block_tokens = parts * Schedule::kBlockTokens;
    const int token_tiles  = (tokens + block_tokens - 1) / block_tokens;
    kKernel<<<row_tiles * token_tiles, Schedule::kThreads,
              bf16_prepare_shared<Schedule::kSharedBytes, kKernel>(), stream>>>(weight, x, out,
                                                                                tokens, parts);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
