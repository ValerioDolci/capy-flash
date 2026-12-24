#pragma once

// Row/tokens tiled MMA of a row-split K-quant (Schedule::Format) x BF16. Scaled weights are
// materialized as BF16; accumulation is FP32. N/K/T stay runtime values and the launcher owns
// bounds.

#include "ops/common/mma.cuh"
#include "ops/linear/rowsplit/rowsplit_mma_schedule.cuh"
#include "ops/linear/rowsplit/rowsplit_operands.cuh"

namespace ninfer::ops::detail {

// High is the type of the plane of high bits: `const std::uint8_t`, or nothing for a format without
// one, whose kernel then has no such parameter.
template <class Schedule, bool Full, class Output, class Epilogue, class... High>
__global__
__launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void rowsplit_a16_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    High* __restrict__... high, const std::uint8_t* __restrict__ scales, Output output,
    Epilogue epilogue, std::int32_t rows, std::int32_t k, std::int32_t cols, std::int32_t padded_k,
    std::int32_t token_begin) {
    using Format       = typename Schedule::Format;
    constexpr int BM   = Schedule::kBlockRows;
    constexpr int BN   = Schedule::kBlockTokens;
    constexpr int BK   = Schedule::kBlockK;
    constexpr int WM   = Schedule::kWarpRows;
    constexpr int WN   = Schedule::kWarpTokens;
    constexpr int MT   = Schedule::kMmaRows;
    constexpr int NT   = Schedule::kMmaTokens;
    constexpr int KSUB = Schedule::kMmaKSteps;
    constexpr int S    = Schedule::kStages;
    constexpr int BS   = Schedule::kActivationStages;
    constexpr int GPB  = Schedule::kGroupsPerK;
    constexpr int CB   = Format::kCodeBytesPerGroup;
    constexpr int HB   = Format::kHighBytesPerGroup;
    constexpr int SB   = Schedule::kScaleBytes;

    static_assert(sizeof...(High) == (HB != 0 ? 1 : 0));

    __shared__ __align__(16) __nv_bfloat16 As[BM * BK];
    __shared__ __align__(16) __nv_bfloat16 Bs[BS][BN * BK];
    __shared__ __align__(16) std::uint8_t Cr[S][BM * GPB * CB];
    // Never referenced, so not reserved, when the format has no high bits.
    __shared__ __align__(16) std::uint8_t Hr[S][BM * GPB * (HB != 0 ? HB : 1)];
    __shared__ __align__(16) std::uint8_t Sr[S][BM * GPB * SB];

    const int groups_per_row = padded_k / Format::kGroupK;
    const int tid            = static_cast<int>(threadIdx.x);
    const int warp           = tid >> 5;
    const int lane           = tid & 31;
    const int warp_row       = warp / Schedule::kWarpGridTokens;
    const int warp_col       = warp % Schedule::kWarpGridTokens;
    const int mma_row        = lane >> 2;
    const int mma_col        = lane & 3;

    const int row0 = static_cast<int>(blockIdx.x) * BM;
    const int col0 = static_cast<int>(blockIdx.y) * BN;

    float accum[MT][NT][4];
#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            accum[mi][ni][0] = 0.0f;
            accum[mi][ni][1] = 0.0f;
            accum[mi][ni][2] = 0.0f;
            accum[mi][ni][3] = 0.0f;
        }
    }

    const int k_tiles = padded_k / BK;

    const int a_matrix     = lane >> 3;
    const int a_inner_row  = lane & 7;
    const int a_row_offset = a_inner_row + ((a_matrix & 1) << 3);
    const int a_col_offset = (a_matrix >> 1) << 3;
    const int b_inner_row  = lane & 7;
    const int b_k_offset   = ((lane >> 3) & 1) << 3;

    auto stage_activation = [&](int stage, int k_tile) {
        const int k0 = k_tile * BK;
#pragma unroll 1
        for (int item = tid; item < BN * (BK / 8); item += Schedule::kThreads) {
            const int local_col = item / (BK / 8);
            const int k8        = item - local_col * (BK / 8);
            const int kk        = k0 + k8 * 8;
            const int col       = col0 + local_col;
            auto* dst           = &Bs[stage][local_col * BK + gemm_swz64(local_col, k8 * 8)];
            if (Full || (col < cols && kk + 8 <= k)) {
                cp_async<16, Cache::cg>(dst, &x[static_cast<std::int64_t>(col) * k + kk]);
            } else {
                store_vec(dst, make_int4(0, 0, 0, 0));
            }
        }
    };

    const auto valid_group = [&](int row, int group) {
        if constexpr (Full) {
            return true;
        } else if constexpr (Format::kPartialGroups) {
            return row < rows && group < (k + 63) / 64;
        } else {
            return row < rows;
        }
    };

    auto stage_quant = [&](int stage, int k_tile) {
        const int group0 = (k_tile * BK) / Format::kGroupK;
#pragma unroll 1
        for (int item = tid; item < BM * GPB * 2; item += Schedule::kThreads) {
            const int row_group = item >> 1;
            const int half      = item & 1;
            const int local_row = row_group / GPB;
            const int group     = row_group - local_row * GPB;
            const int row       = row0 + local_row;
            auto* dst           = &Cr[stage][row_group * CB + half * 16];
            if (valid_group(row, group0 + group)) {
                const std::int64_t group_index =
                    static_cast<std::int64_t>(row) * groups_per_row + group0 + group;
                cp_async<16, Cache::cg>(dst, &codes[group_index * CB + half * 16]);
            } else {
                store_vec(dst, make_int4(0, 0, 0, 0));
            }
        }

        if constexpr (HB == 16) {
#pragma unroll 1
            for (int row_group = tid; row_group < BM * GPB; row_group += Schedule::kThreads) {
                const int local_row = row_group / GPB;
                const int group     = row_group - local_row * GPB;
                const int row       = row0 + local_row;
                auto* dst           = &Hr[stage][row_group * HB];
                if (valid_group(row, group0 + group)) {
                    const std::int64_t group_index =
                        static_cast<std::int64_t>(row) * groups_per_row + group0 + group;
                    cp_async<16, Cache::cg>(dst, (high, ...) + group_index * HB);
                } else {
                    store_vec(dst, make_int4(0, 0, 0, 0));
                }
            }
        } else if constexpr (HB == 8) {
            // A 16-byte copy takes the high bits of two groups where the K tile holds pairs.
            constexpr int kGroups = GPB % 2 == 0 ? 2 : 1;
            for (int item = tid; item < BM * GPB / kGroups; item += Schedule::kThreads) {
                const int local_row = item / (GPB / kGroups);
                const int group     = (item % (GPB / kGroups)) * kGroups;
                const int row       = row0 + local_row;
                const bool valid    = valid_group(row, group0 + group);
                const std::int64_t index =
                    valid ? std::int64_t(row) * groups_per_row + group0 + group : 0;
                cp_async_zfill<kGroups * HB, kGroups == 2 ? Cache::cg : Cache::ca>(
                    &Hr[stage][item * kGroups * HB], (high, ...) + index * HB,
                    valid ? kGroups * HB : 0);
            }
        }

#pragma unroll 1
        for (int row_group = tid; row_group < BM * GPB; row_group += Schedule::kThreads) {
            const int local_row   = row_group / GPB;
            const int group       = row_group - local_row * GPB;
            const int row         = row0 + local_row;
            const int scale_group = group0 + group;
            auto* dst             = &Sr[stage][row_group * SB];
            auto* scale           = reinterpret_cast<std::uint16_t*>(dst);
            if (valid_group(row, scale_group)) {
                const std::int64_t group_index =
                    static_cast<std::int64_t>(row) * groups_per_row + scale_group;
                const int aligned_group = scale_group & ~1;
                const std::int64_t aligned_index =
                    static_cast<std::int64_t>(row) * groups_per_row + aligned_group;
                if (aligned_group + 1 < groups_per_row) {
                    cp_async<4>(dst, &scales[aligned_index * 2]);
                } else {
                    scale[0] = *reinterpret_cast<const std::uint16_t*>(&scales[group_index * 2]);
                    scale[1] = 0;
                }
            } else {
                dst[0] = 0;
                dst[1] = 0;
                dst[2] = 0;
                dst[3] = 0;
            }
        }
    };

    auto stage_inputs = [&](int stage, int k_tile) {
        stage_activation(stage, k_tile);
        stage_quant(stage, k_tile);
    };

    auto decode_weight = [&](int stage, int k_tile) {
        const int scale_group = (k_tile * BK) / Format::kGroupK;
        for (int local_row = warp; local_row < BM; local_row += Schedule::kWarps) {
            auto* dst = &As[local_row * BK];
#pragma unroll
            for (int group = 0; group < GPB; ++group) {
                const int staged_group = local_row * GPB + group;
                const std::uint8_t* scale_ptr =
                    &Sr[stage][staged_group * SB + ((scale_group + group) & 1) * 2];
                __nv_bfloat162 weights;
                if constexpr (HB == 0) {
                    weights =
                        Format::MmaDecode::decode_pair(Cr[stage], scale_ptr, staged_group, lane);
                } else {
                    weights = Format::MmaDecode::decode_pair(Cr[stage], Hr[stage], scale_ptr,
                                                             staged_group, lane);
                }
                const int shared_col = gemm_swz64(local_row, group * Format::kGroupK + 2 * lane);
                store_vec(&dst[shared_col], weights);
            }
        }
    };

    if constexpr (BS == S) {
#pragma unroll
        for (int stage = 0; stage < S; ++stage) {
            if (stage < k_tiles) { stage_inputs(stage, stage); }
            cp_commit();
        }
    } else {
#pragma unroll
        for (int stage = 0; stage < S; ++stage) {
            if (stage < k_tiles) { stage_quant(stage, stage); }
            cp_commit();
        }
        if (k_tiles > 0) { stage_activation(0, 0); }
        cp_commit();
    }

    for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
        const int stage = k_tile % S;
        if constexpr (BS == S) {
            cp_wait<S - 1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        decode_weight(stage, k_tile);
        __syncthreads();

        if constexpr (BS != S) {
            const int prefetch_quant_tile = k_tile + S;
            if (prefetch_quant_tile < k_tiles) { stage_quant(stage, prefetch_quant_tile); }
            cp_commit();
        }

        unsigned a_frag[MT][4];
        unsigned b_frag[NT][2];
#pragma unroll
        for (int ki = 0; ki < KSUB; ++ki) {
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int row = warp_row * WM + mi * 16 + a_row_offset;
                const int col = ki * 16 + a_col_offset;
                ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            smem_addr(&As[row * BK + gemm_swz64(row, col)]));
            }
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int row = warp_col * WN + ni * 8 + b_inner_row;
                const int col = ki * 16 + b_k_offset;
                ldmatrix_x2(b_frag[ni][0], b_frag[ni][1],
                            smem_addr(&Bs[BS == 1 ? 0 : stage][row * BK + gemm_swz64(row, col)]));
            }
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    mma_bf16(accum[mi][ni][0], accum[mi][ni][1], accum[mi][ni][2], accum[mi][ni][3],
                             a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                             b_frag[ni][0], b_frag[ni][1]);
                }
            }
        }

        __syncthreads();
        if constexpr (BS == S) {
            const int prefetch_tile = k_tile + S;
            if (prefetch_tile < k_tiles) { stage_inputs(stage, prefetch_tile); }
            cp_commit();
        } else {
            const int next_tile = k_tile + 1;
            if (next_tile < k_tiles) { stage_activation(0, next_tile); }
            cp_commit();
        }
    }

    if constexpr (requires {
                      epilogue.template finish_tile<Schedule, Full>(
                          output, Bs[0], accum, row0, token_begin + col0, rows, token_begin + cols);
                  }) {
        epilogue.template finish_tile<Schedule, Full>(output, Bs[0], accum, row0,
                                                      token_begin + col0, rows, token_begin + cols);
    } else {
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int row0 = static_cast<int>(blockIdx.x) * BM + warp_row * WM + mi * 16 + mma_row;
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int token0 = col0 + warp_col * WN + ni * 8 + 2 * mma_col;
                const auto store = [&](int row, int token, float value) {
                    if (Full || (row < rows && token < cols)) {
                        const int global_token = token_begin + token;
                        output.store(row, global_token, epilogue.apply(row, global_token, value));
                    }
                };
                store(row0, token0, accum[mi][ni][0]);
                store(row0, token0 + 1, accum[mi][ni][1]);
                store(row0 + 8, token0, accum[mi][ni][2]);
                store(row0 + 8, token0 + 1, accum[mi][ni][3]);
            }
        }
    }
}

} // namespace ninfer::ops::detail
