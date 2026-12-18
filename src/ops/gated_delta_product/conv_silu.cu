// Implements: gdp_conv_silu of include/ninfer/ops/gated_delta_product.h
// SIMT route: a thread owns 8 adjacent channels of one row over a tile of columns and slides the
// width-4 window in registers; the tile at column 0 reads the source history and, when
// committing, also writes the destination history, so an in-place row reads before it writes.
#include "ops/gated_delta_product/launch.h"

#include "core/device.h" // CUDA_CHECK
#include "ops/common/pdl_launch.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail::gated_delta_product {
namespace {

constexpr int kVec         = 8;
constexpr int kBlock       = 128;
constexpr int kTileColumns = 16;
constexpr int kTaps        = 4;

__device__ __forceinline__ void unpack(const uint4& raw, float (&v)[kVec]) {
    const auto* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < kVec / 2; ++i) {
        const float2 f = __bfloat1622float2(h[i]);
        v[2 * i]       = f.x;
        v[2 * i + 1]   = f.y;
    }
}

__device__ __forceinline__ uint4 pack(const float (&v)[kVec]) {
    uint4 raw;
    auto* h = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < kVec / 2; ++i) { h[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]); }
    return raw;
}

__device__ __forceinline__ uint4 load(const void* base, std::int64_t index) {
    return *reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(base) + index);
}

__device__ __forceinline__ void store(void* base, std::int64_t index, const uint4& raw) {
    *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(base) + index) = raw;
}

__device__ __forceinline__ float silu(float x) { return x / (1.0F + expf(-x)); }

__global__ void __launch_bounds__(kBlock) conv_silu_kernel(ConvArgs a) {
    const int channels = a.heads * kConvRowsPerHead;
    const int channel =
        (static_cast<int>(blockIdx.x) * kBlock + static_cast<int>(threadIdx.x)) * kVec;
    const bool live = channel < channels;
    // Taps are weights (weight[c,j] at j*C + c): loaded before the dependency wait.
    float taps[kTaps][kVec];
    if (live) {
#pragma unroll
        for (int j = 0; j < kTaps; ++j) {
            unpack(load(a.weight, static_cast<std::int64_t>(j) * channels + channel), taps[j]);
        }
    }
    // Launch contract: selectors and source histories are complete before the preceding kernel
    // starts, so they load while it still runs; x is read after the wait.
    const int row              = static_cast<int>(blockIdx.z);
    const int columns          = a.columns;
    const int first            = static_cast<int>(blockIdx.y) * kTileColumns;
    const int last             = min(columns, first + kTileColumns);
    const int source           = live ? a.source[row] : -1;
    const bool valid           = source >= 0 && source < a.slots;
    const std::int64_t column0 = static_cast<std::int64_t>(row) * columns; // x column of (0,row)

    // window[j] holds column first-3+j.
    uint4 history[kConvHistory];
    float window[kConvHistory][kVec];
    if (valid && first == 0) {
#pragma unroll
        for (int j = 0; j < kConvHistory; ++j) {
            history[j] =
                load(a.states,
                     (static_cast<std::int64_t>(source) * kConvHistory + j) * channels + channel);
            unpack(history[j], window[j]);
        }
    }
    pdl_enter();
    if (!valid) { return; }
    if (first != 0) {
#pragma unroll
        for (int j = 0; j < kConvHistory; ++j) {
            unpack(load(a.x, (column0 + first - kConvHistory + j) * channels + channel), window[j]);
        }
    }

    void* out             = a.q_out;
    std::int32_t out_rows = kQueryRowsPerHead * a.heads;
    int out_channel       = channel;
    if (channel >= kQueryRowsPerHead * a.heads) {
        out_channel -= kQueryRowsPerHead * a.heads;
        out      = a.k_out;
        out_rows = kKeyRowsPerHead * a.heads;
        if (out_channel >= kKeyRowsPerHead * a.heads) {
            out_channel -= kKeyRowsPerHead * a.heads;
            out      = a.v_out;
            out_rows = kValueRowsPerHead * a.heads;
        }
    }

    for (int column = first; column < last; ++column) {
        const std::int64_t index = (column0 + column) * channels + channel;
        const uint4 raw          = load(a.x, index);
        float x[kVec];
        unpack(raw, x);
        float y[kVec];
#pragma unroll
        for (int c = 0; c < kVec; ++c) {
            float acc = taps[0][c] * window[0][c];
            acc       = fmaf(taps[1][c], window[1][c], acc);
            acc       = fmaf(taps[2][c], window[2][c], acc);
            acc       = fmaf(taps[3][c], x[c], acc);
            y[c]      = silu(acc);
        }
        store(out, (column0 + column) * out_rows + out_channel, pack(y));
        if (a.record != nullptr) { store(a.record, index, raw); }
#pragma unroll
        for (int c = 0; c < kVec; ++c) {
            window[0][c] = window[1][c];
            window[1][c] = window[2][c];
            window[2][c] = x[c];
        }
    }

    if (a.destination != nullptr && first == 0) {
        const int destination = a.destination[row];
        if (destination < 0 || destination >= a.slots) { return; }
        // Column j of the new history is entry columns + j of [old history | x].
#pragma unroll
        for (int j = 0; j < kConvHistory; ++j) {
            const int entry = columns + j;
            uint4 raw       = history[2];
            if (entry >= kConvHistory) {
                raw = load(a.x, (column0 + entry - kConvHistory) * channels + channel);
            } else if (entry == 1) {
                raw = history[1];
            }
            store(a.states,
                  (static_cast<std::int64_t>(destination) * kConvHistory + j) * channels + channel,
                  raw);
        }
    }
}

} // namespace

void conv_silu_launch(const ConvArgs& args, cudaStream_t stream) {
    const int vectors = args.heads * kConvRowsPerHead / kVec;
    const dim3 grid(static_cast<unsigned>((vectors + kBlock - 1) / kBlock),
                    static_cast<unsigned>((args.columns + kTileColumns - 1) / kTileColumns),
                    static_cast<unsigned>(args.rows));
    launch_maybe_dependent(args.columns <= kDependentLaunchMaxTokens, grid, dim3(kBlock), 0, stream,
                           conv_silu_kernel, args);
}

} // namespace ninfer::ops::detail::gated_delta_product
