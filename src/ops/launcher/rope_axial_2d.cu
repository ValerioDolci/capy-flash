// ninfer::ops - rope_axial_2d launcher: one CTA per token.
#include "ops/launcher/rope.h"

#include "core/device.h" // CUDA_CHECK
#include "ops/kernel/rope_axial_2d.cuh"
#include "ops/kernel/rope_pixtral_2d.cuh"

#include <cmath>
#include <cstdint>

namespace ninfer::ops::detail {

void rope_axial_2d_launch(const Tensor& positions, float theta, Tensor& q, Tensor& k,
                          cudaStream_t stream) {
    RopeAxial2dFrequencies frequencies{};
    for (int i = 0; i < 16; ++i) {
        frequencies.value[i] =
            static_cast<float>(std::pow(static_cast<double>(theta), -2.0 * i / 32.0));
    }
    const std::int32_t tokens = q.ne[2];
    constexpr auto kElement   = static_cast<std::int64_t>(sizeof(__nv_bfloat16));
    rope_axial_2d_kernel<<<static_cast<unsigned>(tokens), kRopeAxial2dThreads, 0, stream>>>(
        static_cast<const std::int32_t*>(positions.data), static_cast<__nv_bfloat16*>(q.data),
        static_cast<__nv_bfloat16*>(k.data), tokens, q.nb[2] / kElement, k.nb[2] / kElement,
        frequencies);
    CUDA_CHECK(cudaGetLastError());
}

void rope_pixtral_2d_launch(const Tensor& positions, float theta, Tensor& q, Tensor& k,
                            cudaStream_t stream) {
    RopePixtral2dFrequencies frequencies{};
    for (int j = 0; j < 64; ++j) {
        const int i = j < 32 ? 2 * j : 2 * (j - 32) + 1;
        frequencies.value[j] =
            static_cast<float>(std::pow(static_cast<double>(theta), -2.0 * i / 128.0));
    }
    const std::int32_t tokens = q.ne[2];
    constexpr auto kElement   = static_cast<std::int64_t>(sizeof(__nv_bfloat16));
    rope_pixtral_2d_kernel<<<static_cast<unsigned>(tokens), kRopePixtral2dThreads, 0, stream>>>(
        static_cast<const std::int32_t*>(positions.data), static_cast<__nv_bfloat16*>(q.data),
        static_cast<__nv_bfloat16*>(k.data), tokens, q.nb[2] / kElement, k.nb[2] / kElement,
        frequencies);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
