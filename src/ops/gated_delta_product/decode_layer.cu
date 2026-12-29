// Implements: gdp_decode_layer of include/ninfer/ops/gated_delta_product.h
// A cluster of the 4 value tiles of one (head, row). Each CTA convolves the channels it needs (the
// head's q and k, its own 48 value rows) with the arithmetic of gdp_conv_silu, keeps the BF16
// outputs in shared memory, runs the recurrence of recurrent.cuh, and the cluster applies the gate
// norm with the lane order and reduction of gdp_output_gate_norm through distributed shared memory.
// Every value the composed Ops would store is rounded identically, so the bits match.
//
// Shared memory holds kMaxColumns columns. A wider verification window (Wide) runs the same phases
// over successive passes of at most that many columns: the recurrent state stays in registers, and
// `history` takes over the last three inputs of a pass.
#include "ops/gated_delta_product/launch.h"
#include "ops/gated_delta_product/recurrent.cuh"

#include "core/device.h" // CUDA_CHECK
#include "ops/common/pdl_launch.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail::gated_delta_product {
namespace {

constexpr int kMaxColumns        = 8;
constexpr int kQkChannels        = kKeyDim + kHouseholder * kKeyDim;          // 512 per head
constexpr int kTileChannels      = kQkChannels + kHouseholder * kRowsPerTile; // 560 per CTA
constexpr int kChannelsPerThread = (kTileChannels + kThreads - 1) / kThreads; // 5
constexpr float kQueryScale      = 0.088388347648318440550F;                  // 128^-1/2

__device__ __forceinline__ float silu(float x) { return x / (1.0F + expf(-x)); }

template <bool Wide>
__global__ void __cluster_dims__(kTiles, 1, 1) __launch_bounds__(kThreads)
    decode_layer_kernel(DecodeLayerArgs a) {
    namespace cg = cooperative_groups;
    __shared__ __align__(16) float s_q[kMaxColumns][kKeyDim];
    __shared__ __align__(16) float s_k[kMaxColumns][kHouseholder][kKeyDim];
    __shared__ float s_v[kMaxColumns][kHouseholder][kRowsPerTile];
    __shared__ float s_gate[kMaxColumns][1 + kHouseholder];
    __shared__ float s_m[kMaxColumns][kRowsPerTile];
    __shared__ float s_inv[kMaxColumns];

    const cg::cluster_group cluster = cg::this_cluster();
    const int tile                  = static_cast<int>(cluster.block_rank());
    const int head                  = static_cast<int>(blockIdx.y);
    const int row                   = static_cast<int>(blockIdx.z);
    const int tid                   = static_cast<int>(threadIdx.x);
    const int lane                  = tid & 31;
    const int warp                  = tid >> 5;
    const int value_row             = tile * kRowsPerTile + warp * kRowsPerWarp;
    const int heads                 = a.heads;
    const int channels              = heads * kConvRowsPerHead;
    const int columns               = a.columns;
    const bool decode               = a.destination != nullptr;
    const std::int64_t head_state   = static_cast<std::int64_t>(kKeyDim) * kValueDim;

    // Before the wait (weights, and under the launch contract selectors, state and histories).
    const float a_log   = a.a_log[head];
    const float dt_bias = a.dt_bias[head];
    float norm_w[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        norm_w[r] = __bfloat162float(a.norm_weight[head * kValueDim + value_row + r]);
    }
    const int source = a.source[row];
    const bool ok    = source >= 0 && source < a.slots;
    const int valid  = a.valid != nullptr ? a.valid[row] : columns;
    State state;
    if (ok) {
        load_state(state,
                   a.states + (static_cast<std::int64_t>(source) * heads + head) * head_state +
                       static_cast<std::int64_t>(value_row) * kKeyDim,
                   lane);
    }
    int channel[kChannelsPerThread];
    float taps[kChannelsPerThread][4];
    __nv_bfloat16 history[kChannelsPerThread][kConvHistory];
#pragma unroll
    for (int c = 0; c < kChannelsPerThread; ++c) {
        const int idx = tid + c * kThreads;
        channel[c]    = -1;
        if (idx >= kTileChannels || !ok) { continue; }
        if (idx < kKeyDim) {
            channel[c] = kQueryRowsPerHead * head + idx;
        } else if (idx < kQkChannels) {
            channel[c] = kQueryRowsPerHead * heads + kKeyRowsPerHead * head + (idx - kKeyDim);
        } else {
            const int v = idx - kQkChannels;
            channel[c]  = (kQueryRowsPerHead + kKeyRowsPerHead) * heads + kValueRowsPerHead * head +
                         (v / kRowsPerTile) * kValueDim + tile * kRowsPerTile + v % kRowsPerTile;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            taps[c][j] = __bfloat162float(
                a.conv_weight[static_cast<std::int64_t>(j) * channels + channel[c]]);
        }
#pragma unroll
        for (int j = 0; j < kConvHistory; ++j) {
            history[c][j] =
                a.conv_states[(static_cast<std::int64_t>(source) * kConvHistory + j) * channels +
                              channel[c]];
        }
    }
    pdl_enter();
    if (!ok) { return; } // uniform over the cluster (one row)

    __nv_bfloat16 last_x[kChannelsPerThread];
    int first = 0;
    do {
        const int span                  = Wide ? min(columns - first, kMaxColumns) : columns;
        const int span_valid            = valid - first;
        const std::int64_t first_column = static_cast<std::int64_t>(row) * columns + first;
        // Convolution and SiLU of every column, rounded to BF16 as gdp_conv_silu stores them.
#pragma unroll
        for (int c = 0; c < kChannelsPerThread; ++c) {
            if (channel[c] < 0) { continue; }
            const int idx = tid + c * kThreads;
            // q and k channels are shared by the 4 tiles: tile t owns [128 t, 128 t + 128) of them.
            const bool owned = idx >= kQkChannels || idx / kKeyDim == tile;
            float window[kConvHistory];
#pragma unroll
            for (int j = 0; j < kConvHistory; ++j) { window[j] = __bfloat162float(history[c][j]); }
            for (int w = 0; w < span; ++w) {
                const std::int64_t column = first_column + w;
                const std::int64_t at     = column * channels + channel[c];
                const __nv_bfloat16 raw   = a.x[column * a.x_pitch + channel[c]];
                const float x             = __bfloat162float(raw);
                float acc                 = taps[c][0] * window[0];
                acc                       = fmaf(taps[c][1], window[1], acc);
                acc                       = fmaf(taps[c][2], window[2], acc);
                acc                       = fmaf(taps[c][3], x, acc);
                const __nv_bfloat16 out   = __float2bfloat16_rn(silu(acc));
                const float value         = __bfloat162float(out);
                const std::int64_t token  = (first_column + w) * heads + head;
                if (idx < kKeyDim) {
                    s_q[w][idx] = value;
                } else if (idx < kQkChannels) {
                    const int j = (idx - kKeyDim) / kKeyDim, i = (idx - kKeyDim) % kKeyDim;
                    s_k[w][j][i] = value;
                    if (a.key_record != nullptr && owned && w < span_valid) {
                        a.key_record[(token * kHouseholder + j) * kKeyDim + i] = out;
                    }
                } else {
                    const int v = idx - kQkChannels, j = v / kRowsPerTile, r = v % kRowsPerTile;
                    s_v[w][j][r] = value;
                    if (a.value_record != nullptr && w < span_valid) {
                        a.value_record[(token * kHouseholder + j) * kValueDim +
                                       tile * kRowsPerTile + r] = out;
                    }
                }
                if (a.conv_record != nullptr && owned) { a.conv_record[at] = raw; }
                window[0] = window[1];
                window[1] = window[2];
                window[2] = x;
                last_x[c] = raw;
            }
            if constexpr (Wide) {
#pragma unroll
                for (int j = 0; j < kConvHistory; ++j) {
                    history[c][j] = __float2bfloat16(window[j]);
                }
            }
        }
        __syncthreads();

        // Gates and normalized q/k, one warp per column.
        for (int w = warp; w < span; w += kWarps) {
            const std::int64_t column = first_column + w;
            const std::int64_t token  = column * heads + head;
            const float g =
                log_decay(__bfloat162float(a.a[column * a.a_pitch + head]), a_log, dt_bias);
            float beta[kHouseholder];
#pragma unroll
            for (int j = 0; j < kHouseholder; ++j) {
                beta[j] =
                    sigmoid(__bfloat162float(a.b[column * a.b_pitch + head * kHouseholder + j]));
                float4* k4             = reinterpret_cast<float4*>(&s_k[w][j][lane * kKeyPerLane]);
                float key[kKeyPerLane] = {k4->x, k4->y, k4->z, k4->w};
                normalize_lane(key, 1.0F);
                *k4 = make_float4(key[0], key[1], key[2], key[3]);
            }
            float4* q4               = reinterpret_cast<float4*>(&s_q[w][lane * kKeyPerLane]);
            float query[kKeyPerLane] = {q4->x, q4->y, q4->z, q4->w};
            normalize_lane(query, kQueryScale);
            *q4 = make_float4(query[0], query[1], query[2], query[3]);
            if (lane == 0) {
                s_gate[w][0] = g;
#pragma unroll
                for (int j = 0; j < kHouseholder; ++j) { s_gate[w][1 + j] = beta[j]; }
            }
            if (a.gate_record != nullptr && tile == 0 && w < span_valid && lane < kHouseholder) {
                const float beta_j = lane == 0 ? beta[0] : (lane == 1 ? beta[1] : beta[2]);
                reinterpret_cast<float2*>(a.gate_record)[token * kHouseholder + lane] =
                    make_float2(lane == 0 ? g : 0.0F, beta_j);
            }
        }
        __syncthreads();

        // Recurrence; o rounded to BF16 as the composed Op stores it, then the gate.
        for (int w = 0; w < span; ++w) {
            const std::int64_t column = first_column + w;
            float mine                = 0.0F;
            if (w < span_valid) {
                decay(state, s_gate[w][0]);
#pragma unroll
                for (int j = 0; j < kHouseholder; ++j) {
                    const float4 k4 =
                        *reinterpret_cast<const float4*>(&s_k[w][j][lane * kKeyPerLane]);
                    const float key[kKeyPerLane]    = {k4.x, k4.y, k4.z, k4.w};
                    const float value[kRowsPerWarp] = {
                        s_v[w][j][warp * kRowsPerWarp], s_v[w][j][warp * kRowsPerWarp + 1],
                        s_v[w][j][warp * kRowsPerWarp + 2], s_v[w][j][warp * kRowsPerWarp + 3]};
                    householder(state, key, value, s_gate[w][1 + j]);
                }
                const float4 q4 = *reinterpret_cast<const float4*>(&s_q[w][lane * kKeyPerLane]);
                const float query[kKeyPerLane] = {q4.x, q4.y, q4.z, q4.w};
                float o[kRowsPerWarp];
                readout(state, query, o);
#pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r) {
                    if (lane == r) { mine = o[r]; }
                }
            }
            if (lane < kRowsPerWarp) {
                const float o_value = __bfloat162float(__float2bfloat16(mine));
                const float z =
                    __bfloat162float(a.z[column * a.z_pitch + head * kValueDim + value_row + lane]);
                s_m[w][warp * kRowsPerWarp + lane] = o_value * silu(z);
            }
        }
        cluster.sync();

        // Gate norm over the head's 64 values: lane l holds rows 2l and 2l + 1 (tile l / 8), as
        // gdp_output_gate_norm.
        for (int w = warp; w < span; w += kWarps) {
            const float* remote = cluster.map_shared_rank(&s_m[w][0], lane / 8);
            const int local     = (2 * lane) % kRowsPerTile;
            const float m0 = remote[local], m1 = remote[local + 1];
            const float squares = warp_sum(fmaf(m1, m1, m0 * m0));
            if (lane == 0) { s_inv[w] = rsqrtf(squares / static_cast<float>(kValueDim) + a.eps); }
        }
        __syncthreads();
        for (int w = 0; w < span; ++w) {
            if (lane < kRowsPerWarp) {
                const std::int64_t token = (first_column + w) * heads + head;
                const float m            = s_m[w][warp * kRowsPerWarp + lane];
                a.y[token * kValueDim + value_row + lane] =
                    __float2bfloat16_rn(m * s_inv[w] * norm_w[lane]);
            }
        }
        // Remote reads are done before any CTA leaves; every history read of the cluster precedes
        // this.
        cluster.sync();
        first += kMaxColumns;
    } while (Wide && first < columns);

    if (decode) {
        const int destination = a.destination[row];
        if (destination < 0 || destination >= a.slots) { return; }
#pragma unroll
        for (int c = 0; c < kChannelsPerThread; ++c) {
            if (channel[c] < 0) { continue; }
            const int idx = tid + c * kThreads;
            if (!(idx >= kQkChannels || idx / kKeyDim == tile)) { continue; }
            // W = 1: the new history is [history 1, history 2, x].
            __nv_bfloat16* out = a.conv_states +
                                 static_cast<std::int64_t>(destination) * kConvHistory * channels +
                                 channel[c];
            out[0]                                       = history[c][1];
            out[channels]                                = history[c][2];
            out[2 * static_cast<std::int64_t>(channels)] = last_x[c];
        }
        store_state(state,
                    a.states +
                        (static_cast<std::int64_t>(destination) * heads + head) * head_state +
                        static_cast<std::int64_t>(value_row) * kKeyDim,
                    lane);
    }
}

} // namespace

void decode_layer_launch(const DecodeLayerArgs& args, cudaStream_t stream) {
    const dim3 grid(kTiles, static_cast<unsigned>(args.heads), static_cast<unsigned>(args.rows));
    if (args.columns <= kMaxColumns) {
        launch_maybe_dependent(true, grid, dim3(kThreads), 0, stream, decode_layer_kernel<false>,
                               args);
    } else {
        launch_maybe_dependent(true, grid, dim3(kThreads), 0, stream, decode_layer_kernel<true>,
                               args);
    }
}

} // namespace ninfer::ops::detail::gated_delta_product
