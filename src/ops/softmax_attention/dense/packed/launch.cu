#include "ops/softmax_attention/dense/packed/launch.h"

#include "ops/softmax_attention/dense/packed/kernel_d64.cuh"
#include "core/device.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

std::int64_t stride_elements(const Tensor& tensor, int dim) {
    return tensor.nb[dim] / static_cast<std::int64_t>(sizeof(__nv_bfloat16));
}

template <int HeadDim, int Br, int Bc>
void launch_flash(const Tensor& q, const Tensor& k, const Tensor& v, std::int32_t segment_length,
                  std::int32_t query_tiles, Tensor& out, cudaStream_t stream) {
    constexpr int kThreads   = Br * 2;
    constexpr int kRow       = HeadDim == kPackedAttentionD64 ? HeadDim : kPackedAttentionPaddedD;
    constexpr int kSmemBytes = (Br + 2 * Bc) * kRow * static_cast<int>(sizeof(__nv_bfloat16));
    const dim3 grid(static_cast<unsigned>(query_tiles),
                    static_cast<unsigned>(kPackedAttentionHeads), 1u);
    auto* kernel = [] {
        if constexpr (HeadDim == kPackedAttentionD64) {
            return packed_attention_flash_d64_kernel<Br, Bc>;
        } else {
            return packed_attention_flash_kernel<HeadDim, Br, Bc>;
        }
    }();
    kernel<<<grid, kThreads, kSmemBytes, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(k.data),
        static_cast<const __nv_bfloat16*>(v.data), segment_length,
        static_cast<__nv_bfloat16*>(out.data), stride_elements(q, 0), stride_elements(q, 1),
        stride_elements(q, 2), stride_elements(k, 0), stride_elements(k, 1), stride_elements(k, 2),
        stride_elements(v, 0), stride_elements(v, 1), stride_elements(v, 2));
    CUDA_CHECK(cudaGetLastError());
}

template <int HeadDim>
void launch_with_tile(const Tensor& q, const Tensor& k, const Tensor& v,
                      std::int32_t segment_length, std::int32_t tile_size, Tensor& out,
                      cudaStream_t stream) {
    const std::int32_t segments    = q.ne[2] / segment_length;
    const std::int32_t query_tiles = segments * ((segment_length + tile_size - 1) / tile_size);
    switch (tile_size) {
    case 16:
        launch_flash<HeadDim, 16, 16>(q, k, v, segment_length, query_tiles, out, stream);
        return;
    case 32:
        launch_flash<HeadDim, 32, 32>(q, k, v, segment_length, query_tiles, out, stream);
        return;
    case 64:
        launch_flash<HeadDim, 64, 64>(q, k, v, segment_length, query_tiles, out, stream);
        return;
    default:
        throw std::invalid_argument("packed_softmax_attention: invalid uniform tile size");
    }
}

} // namespace

std::int32_t packed_attention_uniform_tile(std::int32_t segment_length) {
    // Measured issued-MMA rates are approximately 3:6:8 for the 16/32/64
    // tiles. Minimize padded tile area divided by that rate.
    constexpr std::int32_t tiles[] = {16, 32, 64};
    constexpr std::int32_t rates[] = {3, 6, 8};
    std::int32_t best_tile         = tiles[0];
    std::int64_t best_padded       = ((segment_length + best_tile - 1) / best_tile) * best_tile;
    std::int64_t best_square       = best_padded * best_padded;
    std::int32_t best_rate         = rates[0];
    for (int i = 1; i < 3; ++i) {
        const std::int64_t padded = ((segment_length + tiles[i] - 1) / tiles[i]) * tiles[i];
        const std::int64_t square = padded * padded;
        if (square * best_rate < best_square * rates[i]) {
            best_tile   = tiles[i];
            best_square = square;
            best_rate   = rates[i];
        }
    }
    return best_tile;
}

void packed_attention_uniform_launch_with_tile(const Tensor& q, const Tensor& k, const Tensor& v,
                                               std::int32_t segment_length, std::int32_t tile_size,
                                               Tensor& out, cudaStream_t stream) {
    if (q.ne[0] == kPackedAttentionD64) {
        launch_with_tile<kPackedAttentionD64>(q, k, v, segment_length, tile_size, out, stream);
    } else if (q.ne[0] == kPackedAttentionD128) {
        launch_with_tile<kPackedAttentionD128>(q, k, v, segment_length, tile_size, out, stream);
    } else {
        launch_with_tile<kPackedAttentionHeadDim>(q, k, v, segment_length, tile_size, out, stream);
    }
}

void packed_attention_uniform_launch(const Tensor& q, const Tensor& k, const Tensor& v,
                                     std::int32_t segment_length, Tensor& out,
                                     cudaStream_t stream) {
    packed_attention_uniform_launch_with_tile(
        q, k, v, segment_length, packed_attention_uniform_tile(segment_length), out, stream);
}

} // namespace ninfer::ops::detail
