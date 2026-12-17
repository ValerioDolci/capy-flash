// Implements: include/ninfer/ops/scaled_residual_add.h
// Finite dispatch: 16-byte packs when D % 8 == 0 and the operands are aligned, scalar otherwise;
// the grid covers the features of a column in x and up to 65535 columns in y.
#include "ops/launcher/scaled_residual_add.h"

#include "core/device.h" // CUDA_CHECK
#include "ops/kernel/scaled_residual_add.cuh"

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {

void scaled_residual_add_launch(const Tensor& gamma, const Tensor& update, Tensor& x,
                                cudaStream_t stream) {
    constexpr int kBlock        = 128;
    const std::int32_t features = x.ne[0];
    const std::int32_t tokens   = x.ne[1];
    const auto addresses        = reinterpret_cast<std::uintptr_t>(gamma.data) |
                           reinterpret_cast<std::uintptr_t>(update.data) |
                           reinterpret_cast<std::uintptr_t>(x.data);
    const bool packed        = features % 8 == 0 && addresses % alignof(Bf16x8Pack) == 0;
    const std::int32_t lanes = packed ? features / 8 : features;
    const dim3 grid(static_cast<unsigned>((lanes + kBlock - 1) / kBlock),
                    static_cast<unsigned>(std::min(tokens, 65535)));
    if (packed) {
        scaled_residual_add_bf16x8_kernel<<<grid, kBlock, 0, stream>>>(
            static_cast<const Bf16x8Pack*>(gamma.data), static_cast<const Bf16x8Pack*>(update.data),
            static_cast<Bf16x8Pack*>(x.data), lanes, tokens);
    } else {
        scaled_residual_add_scalar_kernel<<<grid, kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(gamma.data),
            static_cast<const __nv_bfloat16*>(update.data), static_cast<__nv_bfloat16*>(x.data),
            features, tokens);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
