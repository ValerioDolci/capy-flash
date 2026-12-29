// Implements: gated_delta_product (short route), gated_delta_product_batch_update and
// gated_delta_product_replay_record of include/ninfer/ops/gated_delta_product.h.
// One kernel for the three: a CTA carries 16 value rows of one head of one row through that row's
// columns with the state in registers (recurrent.cuh), so every entry applies the same per-token
// arithmetic and publishes the same bits. Up to kMaxStaged columns, the gates and the normalized
// q/k of every column are computed first (one memory round trip, in parallel across warps) and
// only the state recurrence stays sequential; longer extents load each column in turn.
#include "ops/gated_delta_product/launch.h"
#include "ops/gated_delta_product/recurrent.cuh"

#include "core/device.h" // CUDA_CHECK
#include "ops/common/pdl_launch.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail::gated_delta_product {
namespace {

constexpr int kMaxStaged    = 8;
constexpr float kQueryScale = 0.088388347648318440550F; // 128^-1/2

__device__ __forceinline__ void load_values(const __nv_bfloat16* base,
                                            float (&value)[kRowsPerWarp]) {
    const uint2 bits = *reinterpret_cast<const uint2*>(base);
    const float2 lo  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits.x));
    const float2 hi  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits.y));
    value[0]         = lo.x;
    value[1]         = lo.y;
    value[2]         = hi.x;
    value[3]         = hi.y;
}

// Raw key/value copies and {g_j, beta_j} of one (head, column), by the threads of tile 0.
__device__ __forceinline__ void write_records(const RecurrentArgs& a, std::int64_t token, float g,
                                              const float (&beta)[kHouseholder]) {
    const int t = static_cast<int>(threadIdx.x);
    if (t < 48) {
        reinterpret_cast<uint4*>(a.key_record + token * kHouseholder * kKeyDim)[t] =
            reinterpret_cast<const uint4*>(a.k + token * kHouseholder * kKeyDim)[t];
    } else if (t < 72) {
        reinterpret_cast<uint4*>(a.value_record + token * kHouseholder * kValueDim)[t - 48] =
            reinterpret_cast<const uint4*>(a.v + token * kHouseholder * kValueDim)[t - 48];
    } else if (t < 72 + kHouseholder) {
        const int j        = t - 72;
        const float beta_j = j == 0 ? beta[0] : (j == 1 ? beta[1] : beta[2]);
        reinterpret_cast<float2*>(a.gate_record)[token * kHouseholder + j] =
            make_float2(j == 0 ? g : 0.0F, beta_j);
    }
}

template <bool Staged>
__global__ void __launch_bounds__(kThreads) recurrent_kernel(RecurrentArgs a) {
    constexpr int kStage = Staged ? kMaxStaged : 1;
    __shared__ __align__(16) float s_key[kStage][kHouseholder][kKeyDim];
    __shared__ __align__(16) float s_query[kStage][kKeyDim];
    __shared__ float s_value[kStage][kHouseholder][kRowsPerTile];
    __shared__ float s_gate[kStage][1 + kHouseholder];

    const int tile                = static_cast<int>(blockIdx.x);
    const int head                = static_cast<int>(blockIdx.y);
    const int row                 = static_cast<int>(blockIdx.z);
    const int lane                = static_cast<int>(threadIdx.x) & 31;
    const int warp                = static_cast<int>(threadIdx.x) >> 5;
    const int value_row           = tile * kRowsPerTile + warp * kRowsPerWarp;
    const int heads               = a.heads;
    const float a_log             = a.a_log[head];
    const float dt_bias           = a.dt_bias[head];
    const std::int64_t head_state = static_cast<std::int64_t>(kKeyDim) * kValueDim;

    // Under the early-state launch contract the state tiles and selectors are complete before the
    // preceding kernel starts, so they load while it still runs.
    State state;
    int source             = 0;
    int valid              = a.columns;
    const auto load_source = [&] {
        source = a.source != nullptr ? a.source[row] : 0;
        valid  = a.valid != nullptr ? a.valid[row] : a.columns;
        if (source >= 0 && source < a.slots) {
            load_state(state,
                       a.state_in +
                           (static_cast<std::int64_t>(source) * heads + head) * head_state +
                           static_cast<std::int64_t>(value_row) * kKeyDim,
                       lane);
        }
    };
    if (a.early) { load_source(); }
    pdl_enter();
    if (!a.early) { load_source(); }
    if (source < 0 || source >= a.slots) { return; }

    if constexpr (Staged) {
        for (int w = warp; w < a.columns; w += kWarps) {
            const std::int64_t token =
                (static_cast<std::int64_t>(row) * a.columns + w) * heads + head;
            const float g = log_decay(__bfloat162float(a.a[token]), a_log, dt_bias);
            float beta[kHouseholder];
#pragma unroll
            for (int j = 0; j < kHouseholder; ++j) {
                beta[j] = sigmoid(__bfloat162float(a.b[token * kHouseholder + j]));
                float key[kKeyPerLane];
                load_key_lane(a.k + (token * kHouseholder + j) * kKeyDim, lane, key);
                normalize_lane(key, 1.0F);
                *reinterpret_cast<float4*>(&s_key[w][j][lane * kKeyPerLane]) =
                    make_float4(key[0], key[1], key[2], key[3]);
            }
            float query[kKeyPerLane];
            load_key_lane(a.q + token * kKeyDim, lane, query);
            normalize_lane(query, kQueryScale);
            *reinterpret_cast<float4*>(&s_query[w][lane * kKeyPerLane]) =
                make_float4(query[0], query[1], query[2], query[3]);
            if (lane == 0) {
                s_gate[w][0] = g;
#pragma unroll
                for (int j = 0; j < kHouseholder; ++j) { s_gate[w][1 + j] = beta[j]; }
            }
        }
        for (int i = static_cast<int>(threadIdx.x); i < a.columns * kHouseholder * kRowsPerTile;
             i += kThreads) {
            const int w = i / (kHouseholder * kRowsPerTile);
            const int j = (i / kRowsPerTile) % kHouseholder;
            const int r = i % kRowsPerTile;
            const std::int64_t token =
                (static_cast<std::int64_t>(row) * a.columns + w) * heads + head;
            s_value[w][j][r] = __bfloat162float(
                a.v[(token * kHouseholder + j) * kValueDim + tile * kRowsPerTile + r]);
        }
        __syncthreads();

        for (int w = 0; w < a.columns; ++w) {
            const std::int64_t token =
                (static_cast<std::int64_t>(row) * a.columns + w) * heads + head;
            __nv_bfloat16* out = a.out + token * kValueDim + value_row;
            if (w >= valid) {
                if (lane < kRowsPerWarp) { out[lane] = __float2bfloat16(0.0F); }
                continue;
            }
            decay(state, s_gate[w][0]);
#pragma unroll
            for (int j = 0; j < kHouseholder; ++j) {
                const float4 k4 =
                    *reinterpret_cast<const float4*>(&s_key[w][j][lane * kKeyPerLane]);
                const float key[kKeyPerLane]    = {k4.x, k4.y, k4.z, k4.w};
                const float value[kRowsPerWarp] = {
                    s_value[w][j][warp * kRowsPerWarp], s_value[w][j][warp * kRowsPerWarp + 1],
                    s_value[w][j][warp * kRowsPerWarp + 2], s_value[w][j][warp * kRowsPerWarp + 3]};
                householder(state, key, value, s_gate[w][1 + j]);
            }
            const float4 q4 = *reinterpret_cast<const float4*>(&s_query[w][lane * kKeyPerLane]);
            const float query[kKeyPerLane] = {q4.x, q4.y, q4.z, q4.w};
            float o[kRowsPerWarp];
            readout(state, query, o);
            float mine = 0.0F;
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                if (lane == r) { mine = o[r]; }
            }
            if (lane < kRowsPerWarp) { out[lane] = __float2bfloat16(mine); }
            if (a.key_record != nullptr && tile == 0) {
                const float beta[kHouseholder] = {s_gate[w][1], s_gate[w][2], s_gate[w][3]};
                write_records(a, token, s_gate[w][0], beta);
            }
        }
    } else {
        for (int w = 0; w < a.columns; ++w) {
            const std::int64_t token =
                (static_cast<std::int64_t>(row) * a.columns + w) * heads + head;
            __nv_bfloat16* out = a.out + token * kValueDim + value_row;
            if (w >= valid) {
                if (lane < kRowsPerWarp) { out[lane] = __float2bfloat16(0.0F); }
                continue;
            }
            const float g = log_decay(__bfloat162float(a.a[token]), a_log, dt_bias);
            float beta[kHouseholder];
            float key[kHouseholder][kKeyPerLane];
            float value[kHouseholder][kRowsPerWarp];
#pragma unroll
            for (int j = 0; j < kHouseholder; ++j) {
                const std::int64_t update = token * kHouseholder + j;
                beta[j]                   = sigmoid(__bfloat162float(a.b[update]));
                load_key_lane(a.k + update * kKeyDim, lane, key[j]);
                normalize_lane(key[j], 1.0F);
                load_values(a.v + update * kValueDim + value_row, value[j]);
            }
            float query[kKeyPerLane];
            load_key_lane(a.q + token * kKeyDim, lane, query);
            normalize_lane(query, kQueryScale);

            decay(state, g);
#pragma unroll
            for (int j = 0; j < kHouseholder; ++j) {
                householder(state, key[j], value[j], beta[j]);
            }
            float o[kRowsPerWarp];
            readout(state, query, o);
            float mine = 0.0F;
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                if (lane == r) { mine = o[r]; }
            }
            if (lane < kRowsPerWarp) { out[lane] = __float2bfloat16(mine); }
            if (a.key_record != nullptr && tile == 0) { write_records(a, token, g, beta); }
        }
    }

    if (a.state_out != nullptr) {
        const int destination = a.destination != nullptr ? a.destination[row] : 0;
        if (destination < 0 || destination >= a.slots) { return; }
        store_state(state,
                    a.state_out +
                        (static_cast<std::int64_t>(destination) * heads + head) * head_state +
                        static_cast<std::int64_t>(value_row) * kKeyDim,
                    lane);
    }
}

} // namespace

void recurrent_launch(const RecurrentArgs& args, cudaStream_t stream) {
    const dim3 grid(kTiles, static_cast<unsigned>(args.heads), static_cast<unsigned>(args.rows));
    const bool dependent =
        static_cast<std::int64_t>(args.rows) * args.columns <= kDependentLaunchMaxTokens ||
        args.early;
    if (args.columns <= kMaxStaged) {
        launch_maybe_dependent(dependent, grid, dim3(kThreads), 0, stream, recurrent_kernel<true>,
                               args);
    } else {
        launch_maybe_dependent(dependent, grid, dim3(kThreads), 0, stream, recurrent_kernel<false>,
                               args);
    }
}

} // namespace ninfer::ops::detail::gated_delta_product
