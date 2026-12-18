#pragma once

// ninfer::ops::detail - wide-call route of moe_sigmoid_route (wide.cu).

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Calls of at least this many columns take the wide route where it admits the geometry.
inline constexpr std::int32_t kMoeSigmoidRouteWideMinColumns = 128;

// The operands of the wide route: H a multiple of 64 from 128, E a multiple of 32 up to 512,
// k up to 32, x and the router 16-byte aligned.
[[nodiscard]] bool moe_sigmoid_route_wide_admits(const Tensor& x, const Tensor& router,
                                                 std::int32_t top_k);

void moe_sigmoid_route_wide_launch(const Tensor& x, const Tensor& router, const Tensor& bias,
                                   std::int32_t top_k, float route_scale, Tensor& ids,
                                   Tensor& weights, const std::int32_t* valid_columns,
                                   std::int32_t lane_width, cudaStream_t stream);

} // namespace ninfer::ops::detail
