#pragma once
#include "ops/linear/nvfp4/nvfp4_column_stable.cuh"

#include <cstdint>

// The A16 schedules of one TP2 rank's gate|up at hidden 6656, FFN 19968 ([19968,6656]) up to 16
// columns. The Linear (shapes/n19968_k6656.cu) and linear_swiglu
// (linear_swiglu/nvfp4/nvfp4_linear_swiglu_glimmer.cu) select them here, so a gate or up element
// has the same reduction in both.
namespace ninfer::ops::detail::nvfp4_gate_up_6656 {
inline constexpr std::int32_t kColumnStableTokens = 16;

using OneColumn = nvfp4_column_stable::Generic<8, 8, 2>;

template <int Tokens, int MinBlocksPerSm, int RowTiles>
using Sliced = nvfp4_column_stable::Schedule<8, Tokens, MinBlocksPerSm, RowTiles>;

// launch.template operator()<Schedule>() for a call over `tokens` columns (1..16): one column with
// 16-row CTAs, 2..16 columns 32-row CTAs.
template <class Launch>
decltype(auto) with_schedule(std::int32_t tokens, Launch&& launch) {
    if (tokens == 1) return launch.template operator()<OneColumn>();
    if (tokens <= 8) return launch.template operator()<Sliced<8, 2, 2>>();
    return launch.template operator()<Sliced<16, 1, 2>>();
}
} // namespace ninfer::ops::detail::nvfp4_gate_up_6656
