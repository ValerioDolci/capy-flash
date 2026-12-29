#pragma once

// ninfer::ops::detail - private launch prototypes of the gated_delta_product family.

#include "core/tensor.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail::gated_delta_product {

inline constexpr std::int32_t kQueryRowsPerHead = 128; // q rows of one head in the conv channels
inline constexpr std::int32_t kKeyRowsPerHead   = 384; // 3 keys of 128
inline constexpr std::int32_t kValueRowsPerHead = 192; // 3 values of 64
inline constexpr std::int32_t kConvRowsPerHead =
    kQueryRowsPerHead + kKeyRowsPerHead + kValueRowsPerHead;
inline constexpr std::int32_t kConvHistory        = 3;
inline constexpr std::int32_t kHouseholderUpdates = 3;
inline constexpr std::int32_t kMaxRows            = 8;
inline constexpr std::int32_t kMaxRecordColumns   = 32; // of a verification window

[[nodiscard]] constexpr bool is_supported_heads(std::int32_t heads) noexcept {
    return heads == 24 || heads == 12;
}

struct ConvArgs {
    const void* x                   = nullptr; // BF16 [C,W,B]
    const void* weight              = nullptr; // BF16 [C,4]
    void* states                    = nullptr; // BF16 [C,3,Slots]
    const std::int32_t* source      = nullptr; // I32 [B]
    const std::int32_t* destination = nullptr; // I32 [B] or null (no commit)
    void* record                    = nullptr; // BF16 [C,W,B] or null
    void* q_out                     = nullptr; // BF16 [128H,W,B]
    void* k_out                     = nullptr; // BF16 [384H,W,B]
    void* v_out                     = nullptr; // BF16 [192H,W,B]
    std::int32_t heads              = 0;
    std::int32_t columns            = 0; // W
    std::int32_t rows               = 0; // B
    std::int32_t slots              = 0;
};

void conv_silu_launch(const ConvArgs& args, cudaStream_t stream);

// The recurrent route: `rows` independent rows of `columns` columns each; column c of row r is
// public column r * columns + c of every activation.
struct RecurrentArgs {
    const __nv_bfloat16* q          = nullptr; // [128,H,columns*rows]
    const __nv_bfloat16* k          = nullptr; // [128,3,H,...]
    const __nv_bfloat16* v          = nullptr; // [64,3,H,...]
    const __nv_bfloat16* a          = nullptr; // [H,...]
    const __nv_bfloat16* b          = nullptr; // [3,H,...]
    const float* a_log              = nullptr; // [H]
    const float* dt_bias            = nullptr; // [H]
    const float* state_in           = nullptr; // [128,64,H,slots]
    float* state_out                = nullptr; // [128,64,H,slots] or null (no state write)
    const std::int32_t* source      = nullptr; // [rows] or null (slot 0)
    const std::int32_t* destination = nullptr; // [rows] or null (slot 0)
    const std::int32_t* valid       = nullptr; // [rows] or null (every column valid)
    __nv_bfloat16* key_record       = nullptr; // or null (no records)
    __nv_bfloat16* value_record     = nullptr;
    float* gate_record              = nullptr;
    __nv_bfloat16* out              = nullptr; // [64,H,...]
    std::int32_t heads              = 0;
    std::int32_t columns            = 0;
    std::int32_t rows               = 0;
    std::int32_t slots              = 1;
    // State tiles, selectors and valid columns are complete before the preceding kernel starts
    // (the launch contract of batch_update and replay_record): they load before the wait.
    bool early = false;
};

void recurrent_launch(const RecurrentArgs& args, cudaStream_t stream);

// gdp_decode_layer: conv + recurrence + gate norm of one layer (decode: commit; verification:
// records), W columns of B rows. x, a, b and z advance by their own pitch per column.
struct DecodeLayerArgs {
    const __nv_bfloat16* x           = nullptr; // [704H,W,B]
    const __nv_bfloat16* conv_weight = nullptr; // [704H,4]
    __nv_bfloat16* conv_states       = nullptr; // [704H,3,slots]
    const __nv_bfloat16* a           = nullptr; // [H,W,B]
    const __nv_bfloat16* b           = nullptr; // [3,H,W,B]
    const __nv_bfloat16* z           = nullptr; // [64H,W,B]
    const float* a_log               = nullptr;
    const float* dt_bias             = nullptr;
    const __nv_bfloat16* norm_weight = nullptr; // [64H]
    float* states                    = nullptr; // [128,64,H,slots]
    const std::int32_t* source       = nullptr;
    const std::int32_t* destination  = nullptr; // null: verification (no state writes)
    const std::int32_t* valid        = nullptr;
    __nv_bfloat16* conv_record       = nullptr; // verification only
    __nv_bfloat16* key_record        = nullptr;
    __nv_bfloat16* value_record      = nullptr;
    float* gate_record               = nullptr;
    __nv_bfloat16* y                 = nullptr; // [64H,W,B]
    std::int64_t x_pitch             = 0;       // elements between columns
    std::int64_t a_pitch             = 0;
    std::int64_t b_pitch             = 0;
    std::int64_t z_pitch             = 0;
    float eps                        = 0.0F;
    std::int32_t heads               = 0;
    std::int32_t columns             = 0;
    std::int32_t rows                = 0;
    std::int32_t slots               = 0;
};

void decode_layer_launch(const DecodeLayerArgs& args, cudaStream_t stream);

struct FoldRow {
    std::int32_t source;
    std::int32_t destination;
    std::int32_t commit;
    std::int32_t unused;
};

// Records of `layers` layers (outer index layer * capacity + row) folded into the all-layer state.
struct FoldArgs {
    const __nv_bfloat16* conv_record    = nullptr; // [704H,W,outer]
    const __nv_bfloat16* key_record     = nullptr; // [128,3H,W,outer]
    const __nv_bfloat16* value_record   = nullptr; // [64,3H,W,outer]
    const float* gate_record            = nullptr; // [2,3H,W,outer]
    __nv_bfloat16* conv_state           = nullptr; // layer 0: [704H,3,slots]
    float* recurrent_state              = nullptr; // layer 0: [128,64,H,slots]
    std::int64_t conv_layer_stride      = 0;       // elements
    std::int64_t recurrent_layer_stride = 0;       // elements
    std::int32_t heads                  = 0;
    std::int32_t width                  = 0;
    std::int32_t capacity               = 0;
    std::int32_t layers                 = 0;
    std::int32_t rows                   = 0;
    FoldRow row[kMaxRows]               = {};
};

void fold_launch(const FoldArgs& args, cudaStream_t stream);

void output_gate_norm_launch(const Tensor& o, const Tensor& z, const Tensor& weight, float eps,
                             Tensor& y, cudaStream_t stream);

} // namespace ninfer::ops::detail::gated_delta_product
