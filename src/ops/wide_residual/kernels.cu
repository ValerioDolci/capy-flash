// Implements: include/ninfer/ops/wide_residual.h
// Prefill: one CTA per column (decode widths: the cluster route below). The write updates the
// column's three FP32 streams in place; each read mixes the updated streams, reduces its squares
// over H in a fixed order, and stores one BF16 rounding per element. The per-stream gains are
// evaluated in FP64 and rounded once to FP32.
#include "ops/wide_residual/launch.h"

#include "core/device.h" // CUDA_CHECK
#include "ops/common/pdl_launch.cuh"
#include "ops/common/warp.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr int kVec          = 8; // elements per chunk: one 16-byte BF16 vector, two FP32 vectors
constexpr int kMaxThreads   = 1024;
constexpr int kMaxWarps     = kMaxThreads / 32;
constexpr int kInitBlock    = 256;
constexpr int kCoefficients = 6 + 3 * kWideResidualMaxReads;

__device__ __forceinline__ void unpack_bf16x8(const uint4& raw, float (&v)[kVec]) {
    const auto* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < kVec / 2; ++i) {
        const float2 f = __bfloat1622float2(h[i]);
        v[2 * i]       = f.x;
        v[2 * i + 1]   = f.y;
    }
}

__device__ __forceinline__ uint4 pack_bf16x8(const float (&v)[kVec]) {
    uint4 raw;
    auto* h = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < kVec / 2; ++i) { h[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]); }
    return raw;
}

__device__ __forceinline__ void load_f32x8(const float* p, float (&v)[kVec]) {
    const float4 a = reinterpret_cast<const float4*>(p)[0];
    const float4 b = reinterpret_cast<const float4*>(p)[1];
    v[0]           = a.x;
    v[1]           = a.y;
    v[2]           = a.z;
    v[3]           = a.w;
    v[4]           = b.x;
    v[5]           = b.y;
    v[6]           = b.z;
    v[7]           = b.w;
}

__device__ __forceinline__ void store_f32x8(float* p, const float (&v)[kVec]) {
    reinterpret_cast<float4*>(p)[0] = make_float4(v[0], v[1], v[2], v[3]);
    reinterpret_cast<float4*>(p)[1] = make_float4(v[4], v[5], v[6], v[7]);
}

__device__ __forceinline__ uint4 load_bf16x8(const void* base, std::int64_t index) {
    return *reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(base) + index);
}

// Coefficient i: [0,3) retention ret_s, [3,6) write gain g_s, [6 + 3r, 9 + 3r) read weights of
// read r. Each is evaluated in FP64 and rounded once.
__device__ float coefficient(const WideResidualStepArgs& a, int i) {
    if (i < 3) {
        const double sigmoid_negative =
            1.0 / (1.0 + exp(static_cast<double>(a.retention_logit[i])));
        return static_cast<float>(1.0 - 0.1 * sigmoid_negative);
    }
    if (i < 6) {
        return static_cast<float>(2.0 / (1.0 + exp(-static_cast<double>(a.write_logit[i - 3]))));
    }
    const int read = (i - 6) / 3;
    return static_cast<float>(1.0 /
                              (1.0 + exp(-static_cast<double>(a.read_logit[read][(i - 6) % 3]))));
}

template <int Chunks, int Reads, bool Write>
__global__ void __launch_bounds__(kMaxThreads) wide_residual_step_kernel(WideResidualStepArgs a) {
    __shared__ float coef[kCoefficients];
    __shared__ float partial[Reads][kMaxWarps];
    const int tid = static_cast<int>(threadIdx.x);
    // The gains depend on weights only, so they are evaluated before the dependency wait.
    constexpr int kFirst = Write ? 0 : 6;
    if (tid < 6 + 3 * Reads - kFirst) { coef[kFirst + tid] = coefficient(a, kFirst + tid); }
    pdl_enter();

    const int width           = a.width;
    const std::int64_t column = blockIdx.x;
    float* streams            = a.streams + column * 3 * width;
    float s[Chunks][3][kVec];
    float u[Chunks][kVec];
#pragma unroll
    for (int c = 0; c < Chunks; ++c) {
        const int h = (tid + c * static_cast<int>(blockDim.x)) * kVec;
        if (h >= width) { continue; }
#pragma unroll
        for (int st = 0; st < 3; ++st) { load_f32x8(streams + st * width + h, s[c][st]); }
        if constexpr (Write) {
            unpack_bf16x8(load_bf16x8(a.u0, column * width + h), u[c]);
            if (a.u1 != nullptr) {
                float u1[kVec];
                unpack_bf16x8(load_bf16x8(a.u1, column * width + h), u1);
#pragma unroll
                for (int i = 0; i < kVec; ++i) { u[c][i] += u1[i]; }
            }
        }
    }
    __syncthreads();

    float squares[Reads] = {};
    float m[Chunks][Reads][kVec];
#pragma unroll
    for (int c = 0; c < Chunks; ++c) {
        const int h = (tid + c * static_cast<int>(blockDim.x)) * kVec;
        if (h >= width) { continue; }
        if constexpr (Write) {
#pragma unroll
            for (int st = 0; st < 3; ++st) {
#pragma unroll
                for (int i = 0; i < kVec; ++i) {
                    s[c][st][i] = fmaf(coef[st], s[c][st][i], coef[3 + st] * u[c][i]);
                }
                store_f32x8(streams + st * width + h, s[c][st]);
            }
        }
#pragma unroll
        for (int r = 0; r < Reads; ++r) {
            const float* w = coef + 6 + 3 * r;
#pragma unroll
            for (int i = 0; i < kVec; ++i) {
                m[c][r][i] = fmaf(w[2], s[c][2][i], fmaf(w[1], s[c][1][i], w[0] * s[c][0][i]));
                squares[r] = fmaf(m[c][r][i], m[c][r][i], squares[r]);
            }
        }
    }

    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int warps = static_cast<int>(blockDim.x) >> 5;
#pragma unroll
    for (int r = 0; r < Reads; ++r) {
        const float sum = warp_sum(squares[r]);
        if (lane == 0) { partial[r][warp] = sum; }
    }
    __syncthreads();
    float inv[Reads];
#pragma unroll
    for (int r = 0; r < Reads; ++r) {
        float total = 0.0F;
        for (int w = 0; w < warps; ++w) { total += partial[r][w]; }
        inv[r] = rsqrtf(total / static_cast<float>(width) + a.eps);
    }

#pragma unroll
    for (int c = 0; c < Chunks; ++c) {
        const int h = (tid + c * static_cast<int>(blockDim.x)) * kVec;
        if (h >= width) { continue; }
#pragma unroll
        for (int r = 0; r < Reads; ++r) {
            float weight[kVec];
            unpack_bf16x8(load_bf16x8(a.norm_weight[r], h), weight);
            float y[kVec];
#pragma unroll
            for (int i = 0; i < kVec; ++i) { y[i] = m[c][r][i] * inv[r] * weight[i]; }
            *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(a.out[r]) + column * width + h) =
                pack_bf16x8(y);
        }
    }
}

__global__ void __launch_bounds__(kInitBlock)
    wide_residual_init_kernel(const __nv_bfloat16* __restrict__ e, float* __restrict__ streams,
                              int width, std::int64_t vectors) {
    pdl_enter();
    const int per_column = width / kVec;
    for (std::int64_t v = blockIdx.x * static_cast<std::int64_t>(kInitBlock) + threadIdx.x;
         v < vectors; v += static_cast<std::int64_t>(gridDim.x) * kInitBlock) {
        const std::int64_t column = v / per_column;
        const int h               = static_cast<int>(v % per_column) * kVec;
        float x[kVec];
        unpack_bf16x8(load_bf16x8(e, column * width + h), x);
        float* out = streams + column * 3 * width + h;
#pragma unroll
        for (int st = 0; st < 3; ++st) { store_f32x8(out + st * width, x); }
    }
}

template <int Chunks, int Reads, bool Write>
void launch_step(const WideResidualStepArgs& a, int threads, cudaStream_t stream) {
    launch_maybe_dependent(a.tokens <= kDependentLaunchMaxTokens, dim3(a.tokens), dim3(threads), 0,
                           stream, wide_residual_step_kernel<Chunks, Reads, Write>, a);
}

template <int Chunks>
void launch_step_chunks(const WideResidualStepArgs& a, int threads, cudaStream_t stream) {
    const bool write = a.u0 != nullptr;
    if (a.reads == 1) {
        write ? launch_step<Chunks, 1, true>(a, threads, stream)
              : launch_step<Chunks, 1, false>(a, threads, stream);
    } else {
        write ? launch_step<Chunks, 2, true>(a, threads, stream)
              : launch_step<Chunks, 2, false>(a, threads, stream);
    }
}

int round_up_warp(int n) { return (n + 31) / 32 * 32; }

// Decode and verification widths: a cluster of kClusterCtas CTAs per column splits H, loads the
// norm weights before the dependency wait and reduces the squares through distributed shared
// memory in a fixed order (every CTA sums the same partials in rank order).
constexpr int kClusterCtas      = 8;
constexpr int kClusterMaxTokens = 16;
constexpr int kClusterThreads   = 256;

template <int Reads, bool Write>
__global__ void __cluster_dims__(kClusterCtas, 1, 1) __launch_bounds__(kClusterThreads)
    wide_residual_step_cluster_kernel(WideResidualStepArgs a) {
    namespace cg = cooperative_groups;
    __shared__ float coef[kCoefficients];
    __shared__ float partial[Reads][kClusterThreads / 32];
    __shared__ float cta_sum[Reads];
    const cg::cluster_group cluster = cg::this_cluster();
    const int tid                   = static_cast<int>(threadIdx.x);
    const int rank                  = static_cast<int>(cluster.block_rank());
    const int width                 = a.width;
    const int h                     = (rank * static_cast<int>(blockDim.x) + tid) * kVec;
    const bool live                 = h < width;
    constexpr int kFirst            = Write ? 0 : 6;
    if (tid < 6 + 3 * Reads - kFirst) { coef[kFirst + tid] = coefficient(a, kFirst + tid); }
    float weight[Reads][kVec];
#pragma unroll
    for (int r = 0; r < Reads; ++r) {
        if (live) { unpack_bf16x8(load_bf16x8(a.norm_weight[r], h), weight[r]); }
    }
    pdl_enter();

    const std::int64_t column = blockIdx.x / kClusterCtas;
    float* streams            = a.streams + column * 3 * width;
    float s[3][kVec];
    float u[kVec];
    if (live) {
#pragma unroll
        for (int st = 0; st < 3; ++st) { load_f32x8(streams + st * width + h, s[st]); }
        if constexpr (Write) {
            unpack_bf16x8(load_bf16x8(a.u0, column * width + h), u);
            if (a.u1 != nullptr) {
                float u1[kVec];
                unpack_bf16x8(load_bf16x8(a.u1, column * width + h), u1);
#pragma unroll
                for (int i = 0; i < kVec; ++i) { u[i] += u1[i]; }
            }
        }
    }
    __syncthreads();

    float squares[Reads] = {};
    float m[Reads][kVec];
    if (live) {
        if constexpr (Write) {
#pragma unroll
            for (int st = 0; st < 3; ++st) {
#pragma unroll
                for (int i = 0; i < kVec; ++i) {
                    s[st][i] = fmaf(coef[st], s[st][i], coef[3 + st] * u[i]);
                }
                store_f32x8(streams + st * width + h, s[st]);
            }
        }
#pragma unroll
        for (int r = 0; r < Reads; ++r) {
            const float* w = coef + 6 + 3 * r;
#pragma unroll
            for (int i = 0; i < kVec; ++i) {
                m[r][i]    = fmaf(w[2], s[2][i], fmaf(w[1], s[1][i], w[0] * s[0][i]));
                squares[r] = fmaf(m[r][i], m[r][i], squares[r]);
            }
        }
    }
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int warps = static_cast<int>(blockDim.x) >> 5;
#pragma unroll
    for (int r = 0; r < Reads; ++r) {
        const float sum = warp_sum(squares[r]);
        if (lane == 0) { partial[r][warp] = sum; }
    }
    __syncthreads();
    if (tid < Reads) {
        float sum = 0.0F;
        for (int w = 0; w < warps; ++w) { sum += partial[tid][w]; }
        cta_sum[tid] = sum;
    }
    cluster.sync();
    float inv[Reads];
#pragma unroll
    for (int r = 0; r < Reads; ++r) {
        float total = 0.0F;
#pragma unroll
        for (int q = 0; q < kClusterCtas; ++q) {
            total += *cluster.map_shared_rank(&cta_sum[r], q);
        }
        inv[r] = rsqrtf(total / static_cast<float>(width) + a.eps);
    }
    // No CTA leaves while another may still read its cta_sum.
    cluster.sync();
    if (!live) { return; }
#pragma unroll
    for (int r = 0; r < Reads; ++r) {
        float y[kVec];
#pragma unroll
        for (int i = 0; i < kVec; ++i) { y[i] = m[r][i] * inv[r] * weight[r][i]; }
        *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(a.out[r]) + column * width + h) =
            pack_bf16x8(y);
    }
}

template <int Reads, bool Write>
void launch_step_cluster(const WideResidualStepArgs& a, int threads, cudaStream_t stream) {
    launch_maybe_dependent(true, dim3(a.tokens * kClusterCtas), dim3(threads), 0, stream,
                           wide_residual_step_cluster_kernel<Reads, Write>, a);
}


} // namespace

void wide_residual_init_launch(const Tensor& e, Tensor& streams, cudaStream_t stream) {
    const int width            = e.ne[0];
    const std::int64_t tokens  = e.ne[1];
    const std::int64_t vectors = tokens * (width / kVec);
    const std::int64_t blocks  = (vectors + kInitBlock - 1) / kInitBlock;
    const auto grid            = static_cast<unsigned>(blocks < 65535 ? blocks : 65535);
    launch_maybe_dependent(tokens <= kDependentLaunchMaxTokens, dim3(grid), dim3(kInitBlock), 0,
                           stream, wide_residual_init_kernel,
                           static_cast<const __nv_bfloat16*>(e.data),
                           static_cast<float*>(streams.data), width, vectors);
}

void wide_residual_step_launch(const WideResidualStepArgs& args, cudaStream_t stream) {
    const int vectors = args.width / kVec;
    if (args.tokens <= kClusterMaxTokens) {
        const int threads = round_up_warp((vectors + kClusterCtas - 1) / kClusterCtas);
        const bool write  = args.u0 != nullptr;
        if (args.reads == 1) {
            write ? launch_step_cluster<1, true>(args, threads, stream)
                  : launch_step_cluster<1, false>(args, threads, stream);
        } else {
            write ? launch_step_cluster<2, true>(args, threads, stream)
                  : launch_step_cluster<2, false>(args, threads, stream);
        }
        return;
    }
    if (vectors <= kMaxThreads) {
        launch_step_chunks<1>(args, round_up_warp(vectors), stream);
    } else {
        launch_step_chunks<2>(args, round_up_warp((vectors + 1) / 2), stream);
    }
}

} // namespace ninfer::ops::detail
