#pragma once

// Router values of either element type as FP32: a BF16 value widens exactly, so a BF16 router and
// its FP32 copy give the same bits.

#include <cuda_bf16.h>

namespace ninfer::ops::detail {

__device__ __forceinline__ float router_value(float value) { return value; }

__device__ __forceinline__ float router_value(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

} // namespace ninfer::ops::detail
