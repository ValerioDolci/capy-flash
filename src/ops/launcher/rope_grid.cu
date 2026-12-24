// ninfer::ops - launcher of the axial 2-D RoPEs of the image towers: one CTA per token.
#include "ops/launcher/rope.h"

#include "core/device.h" // CUDA_CHECK
#include "ops/kernel/rope_grid.cuh"

#include <cmath>
#include <cstdint>

namespace ninfer::ops::detail {

template <typename Grid>
void rope_grid_launch(const Tensor& positions, float theta, Tensor& q, Tensor& k,
                      cudaStream_t stream) {
    RopeGridFrequencies<Grid> frequencies{};
    for (int j = 0; j < Grid::kFrequencies; ++j) {
        frequencies.value[j] = static_cast<float>(std::pow(
            static_cast<double>(theta), -2.0 * Grid::index(j) / (2.0 * Grid::kFrequencies)));
    }
    const std::int32_t tokens = q.ne[2];
    constexpr auto kElement   = static_cast<std::int64_t>(sizeof(__nv_bfloat16));
    rope_grid_kernel<Grid><<<static_cast<unsigned>(tokens), Grid::kThreads, 0, stream>>>(
        static_cast<const std::int32_t*>(positions.data), static_cast<__nv_bfloat16*>(q.data),
        static_cast<__nv_bfloat16*>(k.data), tokens, q.nb[2] / kElement, k.nb[2] / kElement,
        frequencies);
    CUDA_CHECK(cudaGetLastError());
}

template void rope_grid_launch<RopeAxialGrid>(const Tensor&, float, Tensor&, Tensor&, cudaStream_t);
template void rope_grid_launch<RopePixtralGrid>(const Tensor&, float, Tensor&, Tensor&,
                                                cudaStream_t);

} // namespace ninfer::ops::detail
