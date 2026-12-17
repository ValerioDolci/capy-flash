#include "ops/kv_cache/append/launch.h"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/kv_cache/append/kernel.cuh"
#include "ops/kv_cache/append/quantized_launch.cuh"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

// FP8 E4M3 key and value codes with one FP16 scale per 256-value row.
struct Fp8Append {
    using Code       = std::uint8_t;
    using KeyScale   = __half;
    using ValueScale = __half;

    template <class Geometry, class Metadata>
    static auto page() {
        return kv_cache_append_full_fp8_page_kernel<Geometry, Metadata>;
    }

    template <class Geometry, class Metadata>
    static auto fill() {
        return kv_cache_append_full_fp8_kernel<Geometry, Metadata>;
    }

    template <class Geometry, bool Masked>
    static auto batch() {
        return kv_cache_append_full_fp8_batch_kernel<Geometry, Masked>;
    }
};

// INT8 key and value codes with one FP16 scale per 64 values.
struct Int8Append {
    using Code       = std::int8_t;
    using KeyScale   = __half;
    using ValueScale = __half;

    template <class Geometry, class Metadata>
    static auto page() {
        return kv_cache_append_full_i8_page_kernel<Geometry, Metadata>;
    }

    template <class Geometry, class Metadata>
    static auto fill() {
        return kv_cache_append_full_i8_kernel<Geometry, Metadata>;
    }

    template <class Geometry, bool Masked>
    static auto batch() {
        return kv_cache_append_full_i8_kernel<Geometry, PagedKVBatchMetadata<Masked>, true>;
    }
};

template <typename Geometry, typename CacheView, typename Metadata>
void launch_bf16(const Tensor& k, const Tensor& v, const Tensor& positions, CacheView cache,
                 Metadata metadata, cudaStream_t stream) {
    const auto tokens           = static_cast<std::int32_t>(k.ne[2]);
    constexpr int Block         = Geometry::KVHeads == 4 ? 128 : 96;
    constexpr int VecElems      = 8;
    const std::int64_t elements = static_cast<std::int64_t>(tokens) * Geometry::KVHeads *
                                  (kKVCacheAppendFullHeadDim / VecElems);
    const int fill_grid = static_cast<int>(div_up(elements, static_cast<std::int64_t>(Block)));
    kv_cache_append_full_bf16_kernel<Geometry, Metadata><<<fill_grid, Block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(k.data), static_cast<const __nv_bfloat16*>(v.data),
        static_cast<const std::int32_t*>(positions.data), metadata,
        static_cast<__nv_bfloat16*>(cache.k_pages.data), static_cast<__half*>(cache.v_pages.data),
        tokens);
    CUDA_CHECK(cudaGetLastError());
}

template <typename CacheView, typename Metadata>
void dispatch_bf16(const Tensor& k, const Tensor& v, const Tensor& positions, CacheView cache,
                   Metadata metadata, cudaStream_t stream) {
    if (k.ne[1] == KVCacheAppendD256Kv4::KVHeads) {
        launch_bf16<KVCacheAppendD256Kv4>(k, v, positions, cache, metadata, stream);
        return;
    }
    launch_bf16<KVCacheAppendD256Kv2>(k, v, positions, cache, metadata, stream);
}

} // namespace

void kv_cache_append_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                            PagedKVLayerView cache, cudaStream_t stream) {
    const PagedKVDirectMetadata metadata{static_cast<const std::int32_t*>(cache.block_table.data)};
    if (cache.storage == KvCacheStorage::Fp8E4M3Row256) {
        dispatch_quantized_append<Fp8Append>(k, v, positions, cache, metadata, stream);
        return;
    }
    if (cache.storage == KvCacheStorage::Int8Group64) {
        dispatch_quantized_append<Int8Append>(k, v, positions, cache, metadata, stream);
        return;
    }
    dispatch_bf16(k, v, positions, cache, metadata, stream);
}

void kv_cache_append_batch_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                  const Tensor& valid_columns, const Tensor& table_rows,
                                  PagedKVBatchLayerView cache, cudaStream_t stream) {
    if (cache.storage == KvCacheStorage::Fp8KeyNvfp4Value) {
        kv_cache_append_k8v4_batch_launch(k, v, positions, valid_columns, table_rows, cache,
                                          stream);
        return;
    }
    if (cache.storage == KvCacheStorage::Nvfp4Group16) {
        kv_cache_append_nvfp4_batch_launch(k, v, positions, valid_columns, table_rows, cache,
                                           stream);
        return;
    }
    if (cache.storage == KvCacheStorage::Fp8E4M3Row256) {
        launch_quantized_append_batch<Fp8Append>(k, v, positions, valid_columns, table_rows, cache,
                                                 stream);
        return;
    }
    if (cache.storage == KvCacheStorage::Int8Group64) {
        launch_quantized_append_batch<Int8Append>(k, v, positions, valid_columns, table_rows, cache,
                                                  stream);
        return;
    }
    const auto launch = [&]<bool Masked>() {
        const PagedKVBatchMetadata<Masked> metadata{
            .tables = static_cast<const std::int32_t*>(cache.block_tables.data),
            .valid_columns =
                Masked ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
            .table_rows   = static_cast<const std::int32_t*>(table_rows.data),
            .table_stride = cache.block_tables.ne[0],
        };
        dispatch_bf16(k, v, positions, cache, metadata, stream);
    };
    if (valid_columns.data == nullptr) {
        launch.template operator()<false>();
    } else {
        launch.template operator()<true>();
    }
}

} // namespace ninfer::ops::detail
