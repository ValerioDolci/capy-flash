// ninfer::ops::detail - asymmetric FP8-K/NVFP4-V append launch ownership.
#include "ops/kv_cache/append/launch.h"

#include "ops/kv_cache/append/k8v4_kernel.cuh"
#include "ops/kv_cache/append/quantized_launch.cuh"

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

// FP8 E4M3 key codes with one FP16 scale per 256-value row, NVFP4 value codes with one E4M3 scale
// byte per 16 values.
struct K8v4Append {
    using Code       = std::uint8_t;
    using KeyScale   = __half;
    using ValueScale = std::uint8_t;

    template <class Geometry, class Metadata>
    static auto page() {
        return kv_cache_append_full_k8v4_page_kernel<Geometry, Metadata>;
    }

    template <class Geometry, class Metadata>
    static auto fill() {
        return kv_cache_append_full_k8v4_kernel<Geometry, Metadata>;
    }

    template <class Geometry, bool Masked>
    static auto batch() {
        return kv_cache_append_full_k8v4_kernel<Geometry, PagedKVBatchMetadata<Masked>, true>;
    }
};

} // namespace

void kv_cache_append_k8v4_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                 PagedKVLayerView cache, cudaStream_t stream) {
    const PagedKVDirectMetadata metadata{static_cast<const std::int32_t*>(cache.block_table.data)};
    dispatch_quantized_append<K8v4Append>(k, v, positions, cache, metadata, stream);
}

void kv_cache_append_k8v4_batch_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                       const Tensor& valid_columns, const Tensor& table_rows,
                                       PagedKVBatchLayerView cache, cudaStream_t stream) {
    launch_quantized_append_batch<K8v4Append>(k, v, positions, valid_columns, table_rows, cache,
                                              stream);
}

} // namespace ninfer::ops::detail
