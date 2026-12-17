#include "ops/kv_cache/append/launch.h"

#include "ops/kv_cache/append/nvfp4_kernel.cuh"
#include "ops/kv_cache/append/quantized_launch.cuh"

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

// NVFP4 key and value codes with one E4M3 scale byte per 16 values.
struct Nvfp4Append {
    using Code       = std::uint8_t;
    using KeyScale   = std::uint8_t;
    using ValueScale = std::uint8_t;

    template <class Geometry, class Metadata>
    static auto page() {
        return kv_cache_append_full_nvfp4_page_kernel<Geometry, Metadata>;
    }

    template <class Geometry, class Metadata>
    static auto fill() {
        return kv_cache_append_full_nvfp4_kernel<Geometry, Metadata>;
    }

    template <class Geometry, bool Masked>
    static auto batch() {
        return kv_cache_append_full_nvfp4_kernel<Geometry, PagedKVBatchMetadata<Masked>, true>;
    }
};

} // namespace

void kv_cache_append_nvfp4_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                  PagedKVLayerView cache, cudaStream_t stream) {
    const PagedKVDirectMetadata metadata{static_cast<const std::int32_t*>(cache.block_table.data)};
    dispatch_quantized_append<Nvfp4Append>(k, v, positions, cache, metadata, stream);
}

void kv_cache_append_nvfp4_batch_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                        const Tensor& valid_columns, const Tensor& table_rows,
                                        PagedKVBatchLayerView cache, cudaStream_t stream) {
    launch_quantized_append_batch<Nvfp4Append>(k, v, positions, valid_columns, table_rows, cache,
                                               stream);
}

} // namespace ninfer::ops::detail
