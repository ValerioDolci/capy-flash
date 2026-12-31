#pragma once

// ninfer::ops::detail - private launches of the relu² routed-expert Ops (moe_relu2.h).

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

// Where the experts of one call live: a bank (expert b = id - first_expert in [0, count), its row
// blocks at b times the strides) or a slot pool (expert id < count resident in slot
// slot_table[id] when that is in [0, slots), its planes at the slot times the strides). Inside an
// expert, up row r has its codes at r * H/2 and scales at r * H/32 of its blocks; the down planes
// are neuron-major (neuron_major.h).
struct Relu2Source {
    const std::uint8_t* up_codes    = nullptr;
    const std::uint8_t* up_scales   = nullptr;
    const std::uint8_t* down_codes  = nullptr;
    const std::uint8_t* down_scales = nullptr;
    std::int64_t up_codes_stride    = 0;
    std::int64_t up_scales_stride   = 0;
    std::int64_t down_codes_stride  = 0;
    std::int64_t down_scales_stride = 0;
    const std::int32_t* slot_table  = nullptr; // null: a bank
    std::int32_t first_expert       = 0;       // bank
    std::int32_t count              = 0;       // bank: E'; pool: slot table entries
    std::int32_t slots              = 0;       // pool

#if defined(__CUDACC__)
    // Bank index or slot of global expert `expert`, or -1 when it is not in the source.
    __device__ __forceinline__ int index_of(int expert) const {
        if (slot_table == nullptr) {
            const int b = expert - first_expert;
            return b >= 0 && b < count ? b : -1;
        }
        if (expert < 0 || expert >= count) { return -1; }
        const int slot = slot_table[expert];
        return slot >= 0 && slot < slots ? slot : -1;
    }

    // Grouping key of global expert `expert` in [0, count), or -1: the bank index, the pool's id.
    __device__ __forceinline__ int key_of(int expert) const {
        const int index = index_of(expert);
        return slot_table == nullptr || index < 0 ? index : expert;
    }
#endif
};

// The (H, I) the kernels are built for (kMoeM5Nano).
inline constexpr int kRelu2Hidden       = 768;
inline constexpr int kRelu2Intermediate = 4096;

// The decode route takes calls (passes) of at most kRelu2DecodeTokens tokens (kMoeSlotsMaxTokens)
// with at most kRelu2MaxTopK positions; its down items are kRelu2DownRows outputs.
inline constexpr int kRelu2DecodeTokens = 8;
inline constexpr int kRelu2MaxTopK      = 64;
inline constexpr int kRelu2DownRows     = 256;

// Keys the workspace sizes plan for in one wide pass (a bank's E', a pool's slot table entries).
inline constexpr int kRelu2PlanKeys = 4096;

// Workspace of the decode route for `tokens` tokens: h (BF16 [T*k][I]), the four parts of o (FP32
// [T*k][4][H]) and the arrival counters, at 256-byte aligned offsets.
[[nodiscard]] std::size_t relu2_decode_bytes(int tokens, int top_k);

// out[:, t] (+)= the relu² experts of the source for `tokens` <= kRelu2DecodeTokens tokens: two
// kernels launched as programmatic dependents (up, then down with the ordered sum), `work` of
// relu2_decode_bytes(tokens, top_k) bytes, 256-byte aligned.
void relu2_decode_launch(const Relu2Source& source, const std::uint16_t* x, const std::int32_t* ids,
                         const float* weights, int tokens, int top_k, bool accumulate, void* work,
                         float* out, cudaStream_t stream);

// The wide route's workspace of one pass: h (BF16 [T*k][I]), o (FP32 [T*k][H]) and the plan
// (I32, relu2_plan_bytes(keys, T*k) bytes).
struct Relu2WideWork {
    std::uint16_t* hidden = nullptr;
    float* o              = nullptr;
    std::int32_t* plan    = nullptr;
};

// The plan (offsets [keys + 1], then the columns sorted by key) and the column groups of the
// group kernels, in one region.
[[nodiscard]] std::size_t relu2_plan_bytes(int keys, int columns);

// Bytes of the column groups of `columns` columns (decode.cu).
[[nodiscard]] std::size_t relu2_groups_bytes(int columns);

// Passes with few columns per key: the column groups of the plan (at most 8 columns of one key)
// and the decode kernels' warps over (group, row tile) items: h and o of every column
// (decode.cu); the merge follows.
void relu2_group_launch(const Relu2Source& source, int keys, const std::uint16_t* x, int top_k,
                        int columns, const std::int32_t* plan, void* groups_work,
                        std::uint16_t* hidden, float* o, cudaStream_t stream);

// out[:, t] (+)= the relu² experts of the source for any `tokens`: the plan of the columns by
// key (keys = E' for a bank, the slot table entries for a pool), the up and down tile kernels and
// the merge.
void relu2_wide_launch(const Relu2Source& source, int keys, const std::uint16_t* x,
                       const std::int32_t* ids, const float* weights, int tokens, int top_k,
                       bool accumulate, const Relu2WideWork& work, float* out, cudaStream_t stream);

} // namespace ninfer::ops::detail
