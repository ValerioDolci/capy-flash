#include "ops/linear/q6/q6_instances.cuh"
#include "ops/linear/rowsplit/rowsplit_linear.cuh"

namespace ninfer::ops::detail {
namespace {

using namespace q6_instances;
using rowsplit_linear::mma;
using rowsplit_linear::simt;
using rowsplit_linear::sliced_k;

// The tables name the widest T of each instance.
// clang-format off: one route per line

// Selected with complete-Op cold CUDA Graph measurements on RTX 5090.
constexpr RowSplitRoute kN248320K5120[]{
    {2, simt<SimtR8T4>},
    {8, sliced_k<SlicedR16T8W4S2>},
    {16, sliced_k<SlicedR32T16W4S2>},
    {32, sliced_k<SlicedR32T32W4S1>},
    {48, mma<MmaR64T48K128>},
    {56, mma<MmaR64T56K128>},
    {64, mma<MmaR64T64K128>},
    {80, mma<MmaR64T80>},
    {96, mma<MmaR64T96>},
    {112, mma<MmaR64T112, MmaR64T112Partial>},
    {kRowSplitAnyTokens, mma<MmaR64T128>},
};

// Qwen4Exp output head [248320, 2560] (Q6 in the `qwen3_8_flash_next_nvfp4` recipe). T selection
// is ninfer-ext's (src/ops/linear/q6/shapes/n248320_k2560.cpp, Apache-2.0), untuned on the
// RTX 5070 Ti.
constexpr RowSplitRoute kN248320K2560[]{
    {2, simt<SimtR8T4>},
    {8, sliced_k<SlicedR16T8W4S2>},
    {16, sliced_k<SlicedR32T16W4S2>},
    {32, sliced_k<SlicedR32T32W4S1>},
    {64, mma<MmaR64T64K128>},
    {96, mma<MmaR64T96>},
    {kRowSplitAnyTokens, mma<MmaR64T128>},
};

constexpr RowSplitRoute kN1152K1536[]{
    {4, simt<SimtR8T4>},
    {16, sliced_k<SlicedR16T8W4S2>},
    {24, sliced_k<SlicedR16T24W4S2>},
    {80, sliced_k<SlicedR16T32W4S2>},
    {384, sliced_k<SlicedR32T32W4S2>},
    // This wider capacity wins both bulk anchors; the tiled MMA wins beyond this wave interval.
    {1152, sliced_k<SlicedR32T64W2S1>},
    {131072, mma<MmaR64T128>},
};

// Qwen4Exp at tp 2: one rank's vocabulary half of the Q6 output head of the
// qwen3_8_flash_next_nvfp4 recipe ([248320,2560] split by rows). Routes measured on a
// [248320,2048] head (the nearest hidden width), untuned on the RTX 5070 Ti.
constexpr RowSplitRoute kN124160K2560[]{
    {1, simt<GemvR4W2G16>},
    // An MTP verification (2..8 columns) on an 8-token tile: the 16-token tile's K split and MMA
    // order, so the same bits, without its padding columns.
    {8, sliced_k<SlicedR32T8W4S2>},
    {16, sliced_k<SlicedR32T16W4S2>},
    {32, sliced_k<SlicedR32T32W4S1>},
    {40, mma<MmaR64T40K128>},
    {48, mma<MmaR64T48K128>},
    {56, mma<MmaR64T56K128>},
    {64, sliced_k<SlicedR32T64W2S1>},
    {72, mma<MmaR64T72K128>},
    {80, mma<MmaR64T80>},
    {96, mma<MmaR64T96>},
    {112, mma<MmaR64T112, MmaR64T112Partial>},
    {kRowSplitAnyTokens, mma<MmaR64T128>},
};

// Draft proposal heads, T = 1 only (the proposal runs one GEMV per column). RTX 5070 Ti, cold L2,
// K = 2560: 708 us for 248 072 rows = 701 GB/s, 317 us for 108 856, vs 999 us / 498 GB/s for the
// full head's T <= 2 route (SimtR8T4, which the full-head shape keeps: plain decode output is
// unchanged).
constexpr RowSplitRoute kDraftHead[]{
    {1, simt<GemvR8W1G8S4Cg>},
};

// clang-format on

constexpr RowSplitShape kShapes[]{
    {248320, 5120, kN248320K5120},
    {248320, 2560, kN248320K2560},
    {1152, 1536, kN1152K1536, 4},
    // Qwen4Exp at tp 2: one rank's vocabulary half of the Q6 output head.
    {124160, 2560, kN124160K2560},
    // Qwen4Exp at hidden 2048 (Qwen4-35B-A3B): the output head and its tp 2 vocabulary half, on the
    // routes and T selection of the K = 2560 head and half.
    {248320, 2048, kN248320K2560},
    {124160, 2048, kN124160K2560},
    // Qwen4Exp draft proposal heads, rows of either output head (a prefix view or the gathered rows
    // of a draft token shortlist, models/qwen3_5/execution/qwen4_draft_head.h).
    {248320, 2560, kDraftHead, 1, true},
    {248320, 2048, kDraftHead, 1, true},
};

} // namespace

std::span<const RowSplitShape> q6_linear_shapes() { return kShapes; }

} // namespace ninfer::ops::detail
