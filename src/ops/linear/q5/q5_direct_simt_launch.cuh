#pragma once
#include "core/device.h"
#include "ops/common/math.h"
#include "ops/common/token_slices.h"
#include "ops/linear/q5/q5_a16_direct_simt.cuh"
#include "ops/linear/rowsplit/rowsplit_operands.cuh"

namespace ninfer::ops::detail {
template <class Schedule, bool TriggerPdl = false, bool JoinPdl = false, bool Dependent = false,
          class Output, class Epilogue>
void launch_q5_a16_direct_simt(const RowSplitLinearOperands<Q5RowSplit>& operands, Output output,
                               Epilogue epilogue, cudaStream_t stream) {
    validate_rowsplit_operands(operands);
    if (operands.k % 8 != 0) throw std::invalid_argument("Q5 direct SIMT requires K aligned to 8");
    if constexpr (Schedule::kStaticK > 0) {
        if (operands.k != Schedule::kStaticK)
            throw std::invalid_argument("Q5 direct SIMT static K differs from operands");
    }
    if constexpr (Schedule::kExactTokens) {
        if (operands.tokens != Schedule::kBlockTokens)
            throw std::invalid_argument("Q5 exact direct SIMT token count differs from schedule");
    }
    for_each_token_slice(operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const dim3 grid(div_up(operands.rows, Schedule::kBlockRows),
                        div_up(count, Schedule::kBlockTokens));
        const dim3 block(Schedule::kThreads);
        const auto* x     = operands.x + std::int64_t(offset) * operands.k;
        const auto launch = [&]<bool FullK, bool FullTokens>() {
            if constexpr (Dependent) {
                CUDA_CHECK(pdl::launch_dependent(
                    {grid, block, 0, stream},
                    q5_a16_direct_simt_kernel<Schedule, FullK, FullTokens, Output, Epilogue,
                                              TriggerPdl, JoinPdl>,
                    x, operands.codes, operands.high, operands.scales, output, epilogue,
                    operands.rows, operands.k, count, operands.padded_k, offset));
            } else {
                q5_a16_direct_simt_kernel<Schedule, FullK, FullTokens, Output, Epilogue, TriggerPdl,
                                          JoinPdl><<<grid, block, 0, stream>>>(
                    x, operands.codes, operands.high, operands.scales, output, epilogue,
                    operands.rows, operands.k, count, operands.padded_k, offset);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        const auto select_tokens = [&]<bool FullK>() {
            if constexpr (Schedule::kExactTokens)
                launch.template operator()<FullK, true>();
            else if (count % Schedule::kBlockTokens == 0)
                launch.template operator()<FullK, true>();
            else
                launch.template operator()<FullK, false>();
        };
        if constexpr (Schedule::kStaticK > 0)
            select_tokens.template operator()<Schedule::kStaticK % Schedule::kBlockK == 0>();
        else if (operands.k % Schedule::kBlockK == 0)
            select_tokens.template operator()<true>();
        else
            select_tokens.template operator()<false>();
    });
}
} // namespace ninfer::ops::detail
