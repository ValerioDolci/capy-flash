// Implements: GdpReplayFoldPlan::execute of include/ninfer/ops/gated_delta_product.h
// Blocks [0, 4H) replay the recurrent state of one (head, 16-row tile) per layer and row with the
// per-token step of recurrent.cuh, one record sub-step at a time (g_1 = g_2 = 0 scale by exactly
// 1); the remaining blocks rebuild the convolution history, 8 channels per thread.
#include "ops/gated_delta_product/launch.h"
#include "ops/gated_delta_product/recurrent.cuh"

#include "core/device.h" // CUDA_CHECK
#include "ops/common/pdl_launch.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail::gated_delta_product {
namespace {

constexpr int kVec = 8;

__device__ void fold_recurrent(const FoldArgs& a, const FoldRow& row, int layer, int outer,
                               int block) {
    const int tile                = block % kTiles;
    const int head                = block / kTiles;
    const int lane                = static_cast<int>(threadIdx.x) & 31;
    const int warp                = static_cast<int>(threadIdx.x) >> 5;
    const int value_row           = tile * kRowsPerTile + warp * kRowsPerWarp;
    const int heads               = a.heads;
    const std::int64_t head_state = static_cast<std::int64_t>(kKeyDim) * kValueDim;
    float* layer_state            = a.recurrent_state + layer * a.recurrent_layer_stride;
    State state;
    load_state(state,
               layer_state + (static_cast<std::int64_t>(row.source) * heads + head) * head_state +
                   static_cast<std::int64_t>(value_row) * kKeyDim,
               lane);
    for (int w = 0; w < row.commit; ++w) {
        const std::int64_t column = static_cast<std::int64_t>(outer) * a.width + w;
#pragma unroll
        for (int j = 0; j < kHouseholder; ++j) {
            const std::int64_t update = (column * heads + head) * kHouseholder + j;
            const float2 gate         = reinterpret_cast<const float2*>(a.gate_record)[update];
            float key[kKeyPerLane];
            load_key_lane(a.key_record + update * kKeyDim, lane, key);
            normalize_lane(key, 1.0F);
            const uint2 bits =
                *reinterpret_cast<const uint2*>(a.value_record + update * kValueDim + value_row);
            const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits.x));
            const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits.y));
            const float value[kRowsPerWarp] = {lo.x, lo.y, hi.x, hi.y};
            decay(state, gate.x);
            householder(state, key, value, gate.y);
        }
    }
    store_state(state,
                layer_state +
                    (static_cast<std::int64_t>(row.destination) * heads + head) * head_state +
                    static_cast<std::int64_t>(value_row) * kKeyDim,
                lane);
}

__device__ void fold_conv(const FoldArgs& a, const FoldRow& row, int layer, int outer, int block) {
    const int channels = a.heads * kConvRowsPerHead;
    const int channel  = (block * kThreads + static_cast<int>(threadIdx.x)) * kVec;
    if (channel >= channels) { return; }
    __nv_bfloat16* history = a.conv_state + layer * a.conv_layer_stride;
    uint4 old[kConvHistory];
#pragma unroll
    for (int j = 0; j < kConvHistory; ++j) {
        old[j] = *reinterpret_cast<const uint4*>(
            history + (static_cast<std::int64_t>(row.source) * kConvHistory + j) * channels +
            channel);
    }
#pragma unroll
    for (int j = 0; j < kConvHistory; ++j) {
        const int entry = row.commit + j; // index into [old history | records]
        uint4 raw       = old[2];
        if (entry >= kConvHistory) {
            raw = *reinterpret_cast<const uint4*>(
                a.conv_record +
                (static_cast<std::int64_t>(outer) * a.width + entry - kConvHistory) * channels +
                channel);
        } else if (entry == 1) {
            raw = old[1];
        }
        *reinterpret_cast<uint4*>(
            history + (static_cast<std::int64_t>(row.destination) * kConvHistory + j) * channels +
            channel) = raw;
    }
}

__global__ void __launch_bounds__(kThreads) fold_kernel(FoldArgs a) {
    pdl_enter();
    const int layer    = static_cast<int>(blockIdx.y);
    const int r        = static_cast<int>(blockIdx.z);
    const FoldRow& row = a.row[r];
    if (row.commit <= 0) { return; }
    const int outer = layer * a.capacity + r;
    const int block = static_cast<int>(blockIdx.x);
    if (block < kTiles * a.heads) {
        fold_recurrent(a, row, layer, outer, block);
    } else {
        fold_conv(a, row, layer, outer, block - kTiles * a.heads);
    }
}

} // namespace

void fold_launch(const FoldArgs& args, cudaStream_t stream) {
    const int channels    = args.heads * kConvRowsPerHead;
    const int conv_blocks = (channels / kVec + kThreads - 1) / kThreads;
    const dim3 grid(static_cast<unsigned>(kTiles * args.heads + conv_blocks),
                    static_cast<unsigned>(args.layers), static_cast<unsigned>(args.rows));
    launch_maybe_dependent(true, grid, dim3(kThreads), 0, stream, fold_kernel, args);
}

} // namespace ninfer::ops::detail::gated_delta_product
