#include "ops/linear/q8/q8_encode.h"

#include "core/device.h"
#include "core/device_scope.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <memory>
#include <stdexcept>

namespace ninfer::ops::detail {

namespace {

constexpr int kGroup = 32;

// One thread per 32-column group of a row: amax, the FP16 scale, the 32 codes.
__global__ void q8_encode_bf16_rows_kernel(const __nv_bfloat16* __restrict__ source,
                                           std::int8_t* __restrict__ codes,
                                           __half* __restrict__ scales, std::int32_t k) {
    const std::int64_t row = blockIdx.x;
    const std::int32_t g   = static_cast<std::int32_t>(threadIdx.x);
    if (g * kGroup >= k) return;
    const __nv_bfloat16* x = source + row * k + g * kGroup;
    float values[kGroup];
    float amax = 0.0F;
#pragma unroll
    for (int i = 0; i < kGroup; ++i) {
        values[i] = __bfloat162float(x[i]);
        amax      = fmaxf(amax, fabsf(values[i]));
    }
    const __half scale = __float2half_rn(fminf(amax / 127.0F, 65504.0F));
    const float d      = __half2float(scale);
    std::int8_t* out   = codes + row * k + g * kGroup;
#pragma unroll
    for (int i = 0; i < kGroup; ++i) {
        const float q = d > 0.0F ? rintf(values[i] / d) : 0.0F;
        out[i]        = static_cast<std::int8_t>(fminf(fmaxf(q, -127.0F), 127.0F));
    }
    scales[row * (k / kGroup) + g] = scale;
}

struct DeviceFree {
    void operator()(void* pointer) const noexcept { (void)cudaFree(pointer); }
};

struct StreamDestroy {
    void operator()(CUstream_st* stream) const noexcept { (void)cudaStreamDestroy(stream); }
};

std::int64_t aligned(std::int64_t value, std::int64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

} // namespace

void q8_encode_bf16_rows(const void* source, void* codes, void* scales, std::int32_t rows,
                         std::int32_t k, cudaStream_t stream) {
    if (rows <= 0 || k <= 0 || k % kGroup != 0 || k / kGroup > 1024) {
        throw std::invalid_argument("q8_encode_bf16_rows: K must be a positive multiple of 32");
    }
    q8_encode_bf16_rows_kernel<<<static_cast<unsigned>(rows), static_cast<unsigned>(k / kGroup), 0,
                                 stream>>>(static_cast<const __nv_bfloat16*>(source),
                                           static_cast<std::int8_t*>(codes),
                                           static_cast<__half*>(scales), k);
    CUDA_CHECK(cudaGetLastError());
}

Weight q8_reencode_bf16_weight_in_place(const Weight& bf16) {
    if (bf16.qtype != QType::BF16 || bf16.qdata == nullptr || bf16.n <= 0 || bf16.k <= 0 ||
        bf16.k % 128 != 0 || bf16.k / kGroup > 1024 || bf16.padded_shape[1] != bf16.k) {
        throw std::invalid_argument(
            "Q8 re-encoding needs a row-major BF16 matrix with K a multiple of 128");
    }
    cudaPointerAttributes attributes{};
    CUDA_CHECK(cudaPointerGetAttributes(&attributes, bf16.qdata));
    if (attributes.type != cudaMemoryTypeDevice) {
        throw std::invalid_argument("Q8 re-encoding needs a weight in device memory");
    }
    const std::int64_t n           = bf16.n;
    const std::int64_t k           = bf16.k;
    const std::int64_t scale_at    = aligned(n * k, 256);
    const std::int64_t scale_bytes = n * (k / kGroup) * 2;
    if (scale_at + scale_bytes > n * k * 2) {
        throw std::logic_error("Q8 re-encoding: the planes exceed the BF16 bytes");
    }

    // Encode into a staging buffer (the planes overlap the rows they are read from), then copy the
    // planes over the BF16 bytes, on a stream of its own.
    const ScopedCurrentDevice restore(attributes.device);
    cudaStream_t raw_stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&raw_stream, cudaStreamNonBlocking));
    const std::unique_ptr<CUstream_st, StreamDestroy> stream(raw_stream);
    void* raw = nullptr;
    CUDA_CHECK(cudaMalloc(&raw, static_cast<std::size_t>(scale_at + scale_bytes)));
    const std::unique_ptr<void, DeviceFree> staging(raw);
    auto* base = const_cast<std::byte*>(static_cast<const std::byte*>(bf16.qdata));
    q8_encode_bf16_rows(bf16.qdata, staging.get(),
                        static_cast<std::byte*>(staging.get()) + scale_at,
                        static_cast<std::int32_t>(n), static_cast<std::int32_t>(k), stream.get());
    CUDA_CHECK(cudaMemcpyAsync(base, staging.get(),
                               static_cast<std::size_t>(scale_at + scale_bytes),
                               cudaMemcpyDeviceToDevice, stream.get()));
    CUDA_CHECK(cudaStreamSynchronize(stream.get()));

    Weight q8               = bf16;
    q8.qtype                = QType::Q8_G32_FP16;
    q8.layout               = QuantLayout::RowSplit;
    q8.group_size           = static_cast<std::uint32_t>(kGroup);
    q8.group                = kGroup;
    q8.qdata                = base;
    q8.qhigh                = nullptr;
    q8.high_plane_bytes     = 0;
    q8.scales               = base + scale_at;
    q8.scale_dtype          = DType::FP16;
    q8.scale_ne[0]          = static_cast<std::int32_t>(k / kGroup);
    q8.scale_ne[1]          = static_cast<std::int32_t>(n);
    q8.scale_ne[2]          = 1;
    q8.scale_ne[3]          = 1;
    q8.scale_nb[0]          = 2;
    q8.scale_nb[1]          = (k / kGroup) * 2;
    q8.scale_nb[2]          = q8.scale_nb[1] * n;
    q8.scale_nb[3]          = q8.scale_nb[2];
    q8.weight_scale_divisor = 0.0F;
    return q8;
}

} // namespace ninfer::ops::detail
