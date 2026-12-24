#pragma once
#include "core/device.h"
#include "ops/common/math.h"
#include "ops/common/token_slices.h"
#include "ops/linear/rowsplit/rowsplit_a16_simt.cuh"
#include "ops/linear/rowsplit/rowsplit_operands.cuh"

namespace ninfer::ops::detail {

template <class Schedule, bool TriggerPdl = false, bool JoinPdl = false, bool Dependent = false,
          class Output, class Epilogue>
void launch_rowsplit_a16_simt(const RowSplitLinearOperands<typename Schedule::Format>& operands,
                              Output output, Epilogue epilogue, cudaStream_t stream) {
    validate_rowsplit_operands(operands);
    constexpr int W   = Schedule::kWarpsPerRow;
    const bool full_k = !Schedule::kPredicated && operands.k % 128 == 0 &&
                        (operands.k / 128) % W == 0 &&
                        (operands.k / 64 / W) % Schedule::kGroupsPerWarpStage == 0;
    for_each_token_slice(operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const dim3 grid(div_up(operands.rows, Schedule::kBlockRows),
                        div_up(count, Schedule::kBlockTokens));
        const dim3 block(Schedule::kThreads);
        const auto* x   = operands.x + static_cast<std::int64_t>(offset) * operands.k;
        const bool full = !Schedule::kPredicated && operands.rows % Schedule::kBlockRows == 0 &&
                          count % Schedule::kBlockTokens == 0;
        const auto launch_kernel = [&]<bool Full, bool FullK, class... High>(High*... high) {
            constexpr auto kernel =
                rowsplit_a16_simt_kernel<Schedule, Full, FullK, Output, Epilogue, TriggerPdl,
                                         JoinPdl, High...>;
            if constexpr (Dependent) {
                CUDA_CHECK(pdl::launch_dependent(
                    {grid, block, 0, stream}, kernel, x, operands.codes, high..., operands.scales,
                    output, epilogue, operands.rows, operands.k, count, operands.padded_k, offset));
            } else {
                rowsplit_a16_simt_kernel<Schedule, Full, FullK, Output, Epilogue, TriggerPdl,
                                         JoinPdl, High...><<<grid, block, 0, stream>>>(
                    x, operands.codes, high..., operands.scales, output, epilogue, operands.rows,
                    operands.k, count, operands.padded_k, offset);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        const auto launch = [&]<bool Full, bool FullK>() {
            if constexpr (Schedule::Format::kHighBytesPerGroup != 0) {
                launch_kernel.template operator()<Full, FullK>(operands.high);
            } else {
                launch_kernel.template operator()<Full, FullK>();
            }
        };
        if (full && full_k)
            launch.template operator()<true, true>();
        else if (full)
            launch.template operator()<true, false>();
        else if (full_k)
            launch.template operator()<false, true>();
        else
            launch.template operator()<false, false>();
    });
}
} // namespace ninfer::ops::detail
