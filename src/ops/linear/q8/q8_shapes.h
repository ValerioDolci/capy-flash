#pragma once

#include "ops/linear/q8/q8_geometry.h"
#include "ops/linear/q8/q8_launch.h"

namespace ninfer::ops::detail {

using Q8N1024K5120   = Q8LinearGeometry<1024, 5120>;
using Q8N4608K4608   = Q8LinearGeometry<4608, 4608>;
using Q8N5120K4608   = Q8LinearGeometry<5120, 4608>;
using Q8N5120K6144   = Q8LinearGeometry<5120, 6144>;
using Q8N5120K10240  = Q8LinearGeometry<5120, 10240>;
using Q8N5120K17408  = Q8LinearGeometry<5120, 17408>;
using Q8N5120K25600  = Q8LinearGeometry<5120, 25600>;
using Q8N6144K5120   = Q8LinearGeometry<6144, 5120>;
using Q8N14336K5120  = Q8LinearGeometry<14336, 5120>;
using Q8N34816K5120  = Q8LinearGeometry<34816, 5120>;
using Q8N248320K5120 = Q8LinearGeometry<248320, 5120>;
// Two-device tensor-parallel halves of the MTP projections and the DFlash2 attention output.
using Q8N5120K2048  = Q8LinearGeometry<5120, 2048>;
using Q8N5120K3072  = Q8LinearGeometry<5120, 3072>;
using Q8N5120K5120  = Q8LinearGeometry<5120, 5120>;
using Q8N5120K8704  = Q8LinearGeometry<5120, 8704>;
using Q8N7168K5120  = Q8LinearGeometry<7168, 5120>;
using Q8N17408K5120 = Q8LinearGeometry<17408, 5120>;
// Two-device vocabulary-row half of a Q8 output head.
using Q8N124160K5120 = Q8LinearGeometry<124160, 5120>;

// The dispatcher admits N/K and positive T; each shape owns its complete T selection.
[[nodiscard]] Q8Launch select_q8_n1024_k5120(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n4608_k4608(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n5120_k4608(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n5120_k25600(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n6144_k5120(std::int32_t tokens);

// Selections shared by a family of shapes (q8_shape_families.cuh); each shape file instantiates
// its family at its own geometry.
template <class Geometry>
[[nodiscard]] Q8Launch select_q8_attn_out(std::int32_t tokens);
template <class Geometry>
[[nodiscard]] Q8Launch select_q8_down(std::int32_t tokens);
template <class Geometry>
[[nodiscard]] Q8Launch select_q8_fc(std::int32_t tokens);
template <class Geometry>
[[nodiscard]] Q8Launch select_q8_attn_qkgv(std::int32_t tokens);
template <class Geometry>
[[nodiscard]] Q8Launch select_q8_gate_up(std::int32_t tokens);
template <class Geometry>
[[nodiscard]] Q8Launch select_q8_vocab_head(std::int32_t tokens);

// Generic routes of the untemplated problems (shapes/generic.cpp): any rows, and few rows over a
// wide K.
[[nodiscard]] Q8Launch select_q8_generic(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_few_rows_wide_k(std::int32_t tokens);

// Qwen4Exp dense projections at decode widths (shapes/qwen4_dense.cu).
[[nodiscard]] Q8Launch select_q8_qwen4_n13312_k2560(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_qwen4_n6656_k2560(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_qwen4_n2560_k6144(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_qwen4_n2560_k3072(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_qwen4_n640_k2560(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_qwen4_n96_k2560(std::int32_t tokens);

// Qwen4Exp decode rows on the register-resident warp-row pipeline (shapes/qwen4_warp_row.cpp).
[[nodiscard]] Q8Launch select_q8_qwen4_rows_k2560(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_qwen4_n2560_k640(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_qwen4_n48_k2560(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_qwen4_rows_k2048(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_qwen4_n2048_k512(std::int32_t tokens);

// Mistral 5 K 3072 rows: the opt-in Q8 GDP input projection (shapes/mistral5_rows.cpp).
[[nodiscard]] Q8Launch select_q8_m5_rows_k3072(std::int32_t tokens);

} // namespace ninfer::ops::detail
