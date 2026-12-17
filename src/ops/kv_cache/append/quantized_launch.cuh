#pragma once
// The append launches shared by the quantized KV formats (FP8, INT8, K8V4, NVFP4). Format gives the
// types of the code and scale planes and the format's kernels: `page` (one CTA per tile of 8 tokens
// and KV head, from 128 tokens when the layer has two KV heads), `fill` (one warp per token and KV
// head) and `batch` (fill over the rows of a [tokens, rows] batch).
#include "core/device.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ops/common/math.h"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/kv_cache/append/geometry.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail {

inline constexpr int kQuantizedAppendBlock = 256;

template <class Format, class Kernel, class CacheView, class Metadata>
void launch_quantized_append_kernel(Kernel kernel, dim3 grid, const Tensor& k, const Tensor& v,
                                    const Tensor& positions, CacheView cache, Metadata metadata,
                                    cudaStream_t stream) {
    kernel<<<grid, kQuantizedAppendBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(k.data), static_cast<const __nv_bfloat16*>(v.data),
        static_cast<const std::int32_t*>(positions.data), metadata,
        static_cast<typename Format::Code*>(cache.k_pages.data),
        static_cast<typename Format::Code*>(cache.v_pages.data),
        static_cast<typename Format::KeyScale*>(cache.k_scale_pages.data),
        static_cast<typename Format::ValueScale*>(cache.v_scale_pages.data),
        static_cast<std::int32_t>(k.ne[2]));
}

template <class Format, class Geometry, class CacheView, class Metadata>
void launch_quantized_append(const Tensor& k, const Tensor& v, const Tensor& positions,
                             CacheView cache, Metadata metadata, cudaStream_t stream) {
    const auto tokens = static_cast<std::int32_t>(k.ne[2]);
    if (tokens >= 128 && Geometry::KVHeads == 2) {
        constexpr int TokensPerTile = 8;
        const int max_tiles         = div_up(tokens + TokensPerTile - 1, TokensPerTile);
        const dim3 grid(static_cast<unsigned>(max_tiles), static_cast<unsigned>(Geometry::KVHeads));
        launch_quantized_append_kernel<Format>(Format::template page<Geometry, Metadata>(), grid, k,
                                               v, positions, cache, metadata, stream);
    } else {
        constexpr int FillWarps       = kQuantizedAppendBlock / 32;
        const std::int64_t fill_units = static_cast<std::int64_t>(tokens) * Geometry::KVHeads;
        const int grid = static_cast<int>(div_up(fill_units, static_cast<std::int64_t>(FillWarps)));
        launch_quantized_append_kernel<Format>(Format::template fill<Geometry, Metadata>(), grid, k,
                                               v, positions, cache, metadata, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

// The geometry from k's KV head count ([D, heads, tokens]): four, otherwise two.
template <class Format, class CacheView, class Metadata>
void dispatch_quantized_append(const Tensor& k, const Tensor& v, const Tensor& positions,
                               CacheView cache, Metadata metadata, cudaStream_t stream) {
    if (k.ne[1] == KVCacheAppendD256Kv4::KVHeads) {
        launch_quantized_append<Format, KVCacheAppendD256Kv4>(k, v, positions, cache, metadata,
                                                              stream);
        return;
    }
    launch_quantized_append<Format, KVCacheAppendD256Kv2>(k, v, positions, cache, metadata, stream);
}

// kv_cache_append_batch_launch for one quantized format: masked when valid_columns has data, and
// Format::batch over [tokens, rows] when k has more than one row.
template <class Format>
void launch_quantized_append_batch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                   const Tensor& valid_columns, const Tensor& table_rows,
                                   PagedKVBatchLayerView cache, cudaStream_t stream) {
    const auto launch = [&]<bool Masked>() {
        const PagedKVBatchMetadata<Masked> metadata{
            .tables = static_cast<const std::int32_t*>(cache.block_tables.data),
            .valid_columns =
                Masked ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
            .table_rows   = static_cast<const std::int32_t*>(table_rows.data),
            .table_stride = cache.block_tables.ne[0],
        };
        if (k.ne[3] > 1) {
            const auto append = [&]<class Geometry>() {
                const dim3 grid(div_up(k.ne[2] * Geometry::KVHeads, 8), 1, k.ne[3]);
                launch_quantized_append_kernel<Format>(Format::template batch<Geometry, Masked>(),
                                                       grid, k, v, positions, cache, metadata,
                                                       stream);
            };
            if (k.ne[1] == KVCacheAppendD256Kv4::KVHeads)
                append.template operator()<KVCacheAppendD256Kv4>();
            else
                append.template operator()<KVCacheAppendD256Kv2>();
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        dispatch_quantized_append<Format>(k, v, positions, cache, metadata, stream);
    };
    if (valid_columns.data == nullptr) {
        launch.template operator()<false>();
    } else {
        launch.template operator()<true>();
    }
}

} // namespace ninfer::ops::detail
