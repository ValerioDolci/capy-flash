// ninfer::ops - Mistral 5 output head with FP32 logits and its greedy selection (m5_head.h).
#include "ninfer/ops/m5_head.h"

#include "core/device.h"
#include "ops/common/validate.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kHeadThreads = 256;
constexpr int kHeadColumns = 8; // columns per pass: the weight is read once per pass

void require(bool condition, const char* op, const std::string& message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

bool is_dense(const Tensor& t, DType dtype) {
    return t.dtype == dtype && t.data != nullptr && t.is_contiguous() && t.numel() > 0;
}

__device__ inline void unpack8(const uint4& bits, float (&out)[8]) {
    const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&bits);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(pairs[j]);
        out[2 * j]     = f.x;
        out[2 * j + 1] = f.y;
    }
}

// One warp per head row; the pass's NC columns of x staged in shared memory ([NC][k]); each lane
// accumulates 8 consecutive k every 256 with FMA, then a butterfly sum across the warp. The
// weight is streamed once per pass (16-byte loads that do not stay in L1).
template <int NC>
__global__ void __launch_bounds__(kHeadThreads)
    head_f32_kernel(const uint4* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                    float* __restrict__ out, int rows, int k, int first, int count) {
    extern __shared__ uint4 tile[]; // count * k BF16
    const int vectors = k / 8;      // uint4 per row
    {
        const auto* src = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(first) * k);
        for (int i = threadIdx.x; i < count * vectors; i += blockDim.x) { tile[i] = src[i]; }
    }
    __syncthreads();
    const int lane  = threadIdx.x % 32;
    const int warps = blockDim.x / 32;
    for (int v = blockIdx.x * warps + threadIdx.x / 32; v < rows; v += gridDim.x * warps) {
        float acc[NC]    = {};
        const uint4* row = w + static_cast<std::size_t>(v) * vectors;
#pragma unroll 4
        for (int i = lane; i < vectors; i += 32) {
            float weight[8];
            unpack8(__ldcs(row + i), weight);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < count) {
                    float xv[8];
                    unpack8(tile[c * vectors + i], xv);
#pragma unroll
                    for (int j = 0; j < 8; ++j) { acc[c] = fmaf(weight[j], xv[j], acc[c]); }
                }
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                acc[c] += __shfl_xor_sync(0xFFFFFFFFU, acc[c], offset);
            }
        }
        if (lane < NC && lane < count) {
            float value = acc[0];
#pragma unroll
            for (int c = 1; c < NC; ++c) {
                if (lane == c) { value = acc[c]; }
            }
            out[static_cast<std::size_t>(first + lane) * rows + v] = value;
        }
    }
}

template <int NC>
void launch_head(const uint4* w, const __nv_bfloat16* x, float* out, int rows, int k, int first,
                 int count, int blocks, cudaStream_t stream) {
    const std::size_t shared = static_cast<std::size_t>(count) * k * sizeof(__nv_bfloat16);
    if (shared > 48U * 1024U) {
        CUDA_CHECK(cudaFuncSetAttribute(head_f32_kernel<NC>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(shared)));
    }
    head_f32_kernel<NC><<<blocks, kHeadThreads, shared, stream>>>(w, x, out, rows, k, first, count);
}

// One block per column: the greedy rows' selection with sample()'s adjustment and mask.
constexpr int kArgmaxThreads = 1024;

__global__ void __launch_bounds__(kArgmaxThreads)
    greedy_argmax_f32_kernel(const float* __restrict__ logits, std::int64_t physical_rows,
                             const SamplingConfig* __restrict__ configs, int domain,
                             std::int32_t* __restrict__ out) {
    const int b                  = blockIdx.x;
    const SamplingConfig* config = configs != nullptr ? configs + b : nullptr;
    if (config != nullptr && config->temperature > 0.0F) { return; }
    const float* column        = logits + static_cast<std::int64_t>(b) * physical_rows;
    const std::int32_t* counts = config != nullptr ? config->token_counts : nullptr;
    const std::uint32_t* words = config != nullptr ? config->mask.words : nullptr;
    const float presence       = config != nullptr ? config->presence_penalty : 0.0F;
    const float frequency      = config != nullptr ? config->frequency_penalty : 0.0F;
    float best                 = -INFINITY;
    int best_index             = -1;
    for (int v = threadIdx.x; v < domain; v += blockDim.x) {
        if (words != nullptr && ((words[v / 32] >> (v % 32)) & 1U) == 0U) { continue; }
        float value = column[v];
        if (counts != nullptr) {
            const std::int32_t c = counts[v];
            value =
                value - presence * static_cast<float>(c > 0) - frequency * static_cast<float>(c);
        }
        if (!isfinite(value)) { continue; }
        if (best_index < 0 || value > best) {
            best       = value;
            best_index = v;
        }
    }
    // Lowest index among equal maxima: each thread's candidates are increasing in v.
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_value = __shfl_xor_sync(0xFFFFFFFFU, best, offset);
        const int other_index   = __shfl_xor_sync(0xFFFFFFFFU, best_index, offset);
        if (other_index >= 0 && (best_index < 0 || other_value > best ||
                                 (other_value == best && other_index < best_index))) {
            best       = other_value;
            best_index = other_index;
        }
    }
    __shared__ float values[kArgmaxThreads / 32];
    __shared__ int indices[kArgmaxThreads / 32];
    const int warp = threadIdx.x / 32;
    if (threadIdx.x % 32 == 0) {
        values[warp]  = best;
        indices[warp] = best_index;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float value = -INFINITY;
        int index   = -1;
        for (int i = 0; i < static_cast<int>(blockDim.x / 32); ++i) {
            if (indices[i] >= 0 &&
                (index < 0 || values[i] > value || (values[i] == value && indices[i] < index))) {
                value = values[i];
                index = indices[i];
            }
        }
        if (index >= 0) { out[b] = index; }
    }
}

__global__ void convert_f32_to_bf16_kernel(const float* __restrict__ x,
                                           __nv_bfloat16* __restrict__ out, std::int64_t n) {
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        out[i] = __float2bfloat16_rn(x[i]);
    }
}

__global__ void concat_rows_f32_kernel(const float* __restrict__ first,
                                       const float* __restrict__ second, float* __restrict__ out,
                                       std::int64_t rows0, std::int64_t rows1, std::int64_t n) {
    const std::int64_t rows = rows0 + rows1;
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t c = i / rows;
        const std::int64_t r = i - c * rows;
        out[i]               = r < rows0 ? first[c * rows0 + r] : second[c * rows1 + (r - rows0)];
    }
}

int elementwise_blocks(std::int64_t n) {
    return static_cast<int>(std::min<std::int64_t>((n + 255) / 256, 4096));
}

} // namespace

void head_f32(const Weight& weight, const Tensor& x, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "head_f32";
    const void* plane        = weight.qdata != nullptr ? weight.qdata : weight.payload;
    const std::int64_t rows  = weight.n;
    const std::int64_t k     = weight.k;
    require(weight.qtype == QType::BF16 && plane != nullptr && rows > 0 && k > 0 &&
                weight.payload_bytes == static_cast<std::uint64_t>(2 * rows * k),
            op, "weight must be a contiguous BF16 [V,K] payload");
    require(k % 256 == 0 && k <= 3072, op, "K must be a multiple of 256 and at most 3072");
    require(reinterpret_cast<std::uintptr_t>(plane) % 16 == 0, op,
            "weight must be 16-byte aligned");
    require(is_dense(x, DType::BF16) && x.ne[0] == k && x.ne[2] == 1 && x.ne[3] == 1, op,
            "x must be contiguous BF16 [K,T]");
    require(reinterpret_cast<std::uintptr_t>(x.data) % 16 == 0, op, "x must be 16-byte aligned");
    const std::int64_t columns = x.ne[1];
    require(is_dense(out, DType::FP32) && out.ne[0] == rows && out.ne[1] == columns &&
                out.ne[2] == 1 && out.ne[3] == 1,
            op, "out must be contiguous FP32 [V,T]");
    require(!detail::overlaps(out, x), op, "out must not overlap x");
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    const int warps  = kHeadThreads / 32;
    const int blocks = static_cast<int>(
        std::min<std::int64_t>((rows + warps - 1) / warps, static_cast<std::int64_t>(sms) * 8));
    const auto* w  = static_cast<const uint4*>(plane);
    const auto* xb = static_cast<const __nv_bfloat16*>(x.data);
    auto* o        = static_cast<float*>(out.data);
    for (std::int64_t first = 0; first < columns; first += kHeadColumns) {
        const int count = static_cast<int>(std::min<std::int64_t>(kHeadColumns, columns - first));
        const int r = static_cast<int>(rows), kk = static_cast<int>(k), f = static_cast<int>(first);
        if (count == 1) {
            launch_head<1>(w, xb, o, r, kk, f, count, blocks, stream);
        } else if (count == 2) {
            launch_head<2>(w, xb, o, r, kk, f, count, blocks, stream);
        } else if (count <= 4) {
            launch_head<4>(w, xb, o, r, kk, f, count, blocks, stream);
        } else {
            launch_head<8>(w, xb, o, r, kk, f, count, blocks, stream);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void greedy_argmax_f32(const Tensor& logits, const SamplingConfig* configs,
                       std::int32_t token_domain, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "greedy_argmax_f32";
    require(is_dense(logits, DType::FP32) && logits.ne[2] == 1 && logits.ne[3] == 1, op,
            "logits must be contiguous FP32 [rows,B]");
    require(token_domain >= 1 && token_domain <= logits.ne[0], op,
            "token_domain must be in [1, logits rows]");
    require(is_dense(out, DType::I32) && out.numel() == logits.ne[1], op,
            "out must be contiguous I32 [B]");
    greedy_argmax_f32_kernel<<<static_cast<unsigned>(logits.ne[1]), kArgmaxThreads, 0, stream>>>(
        static_cast<const float*>(logits.data), logits.ne[0], configs, token_domain,
        static_cast<std::int32_t*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void convert_f32_to_bf16(const Tensor& x, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "convert_f32_to_bf16";
    require(is_dense(x, DType::FP32), op, "x must be contiguous FP32");
    require(is_dense(out, DType::BF16) && out.numel() == x.numel(), op,
            "out must be contiguous BF16 with x's element count");
    require(!detail::overlaps(out, x), op, "out must not overlap x");
    const std::int64_t n = x.numel();
    convert_f32_to_bf16_kernel<<<elementwise_blocks(n), 256, 0, stream>>>(
        static_cast<const float*>(x.data), static_cast<__nv_bfloat16*>(out.data), n);
    CUDA_CHECK(cudaGetLastError());
}

void concat_rows_f32(const Tensor& first, const Tensor& second, Tensor& destination,
                     cudaStream_t stream) {
    constexpr const char* op = "concat_rows_f32";
    require(is_dense(first, DType::FP32) && is_dense(second, DType::FP32) &&
                is_dense(destination, DType::FP32),
            op, "operands must be contiguous FP32");
    const std::int64_t columns = destination.ne[1];
    require(first.ne[1] == columns && second.ne[1] == columns &&
                destination.ne[0] == first.ne[0] + second.ne[0] &&
                destination.numel() == destination.ne[0] * columns,
            op, "destination must be [rows0 + rows1, C] of [rows0, C] and [rows1, C]");
    require(!detail::overlaps(destination, first) && !detail::overlaps(destination, second), op,
            "destination must not overlap an input");
    const std::int64_t n = destination.numel();
    concat_rows_f32_kernel<<<elementwise_blocks(n), 256, 0, stream>>>(
        static_cast<const float*>(first.data), static_cast<const float*>(second.data),
        static_cast<float*>(destination.data), first.ne[0], second.ne[0], n);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
