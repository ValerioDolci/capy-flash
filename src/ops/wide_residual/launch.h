#pragma once

// ninfer::ops::detail - private launch prototypes for the wide residual.

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

inline constexpr int kWideResidualMaxReads = 2;

struct WideResidualStepArgs {
    float* streams                                 = nullptr; // FP32 [H,3,T]
    const void* u0                                 = nullptr; // BF16 [H,T] or null (no write)
    const void* u1                                 = nullptr; // BF16 [H,T] or null
    const float* write_logit                       = nullptr; // FP32 [3] or null (no write)
    const float* retention_logit                   = nullptr; // FP32 [3] or null (no write)
    const float* read_logit[kWideResidualMaxReads] = {};
    const void* norm_weight[kWideResidualMaxReads] = {};
    void* out[kWideResidualMaxReads]               = {};
    int reads                                      = 0;
    int width                                      = 0; // H
    int tokens                                     = 0; // T
    float eps                                      = 0.0F;
};

void wide_residual_init_launch(const Tensor& e, Tensor& streams, cudaStream_t stream);

void wide_residual_step_launch(const WideResidualStepArgs& args, cudaStream_t stream);

} // namespace ninfer::ops::detail
