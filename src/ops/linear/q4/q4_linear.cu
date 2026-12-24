#include "ops/linear/q4/q4_gemv_launch.cuh"
#include "ops/linear/q4/q4_instances.cuh"
#include "ops/linear/rowsplit/rowsplit_linear.cuh"

namespace ninfer::ops::detail {
namespace {

using namespace q4_instances;
using rowsplit_linear::mma;
using rowsplit_linear::simt;
using rowsplit_linear::sliced_k;

template <class Schedule>
void gemv(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q4_a16_gemv<Schedule>(rowsplit_linear_operands<Q4RowSplit>(x, weight),
                                 rowsplit_linear::output(out), LinearIdentityEpilogue{}, stream);
}

// The tables name the widest T of each instance, selected with complete-Op cold CUDA Graph
// measurements on RTX 5090.
// clang-format off: one route per line

constexpr RowSplitRoute kN1024K5120[]{
    {1, gemv<GemvR1W8K5120>},
    {8, simt<SimtR4T4W2G8S2>},
    {32, sliced_k<SlicedR16T16W4S2>},
    {64, sliced_k<SlicedR16T32W4S2>},
    {80, sliced_k<SlicedR16T16W4S2>},
    {320, sliced_k<SlicedR32T32W4S2>},
    {576, sliced_k<SlicedR32T32W2S2>},
    {768, mma<MmaR32T64K64Wr16Wt32S2A2B2>},
    {1280, mma<MmaR32T128K64S2A2>},
    {1344, mma<MmaR32T64K64Wr16Wt32S2A2B2>},
    {kRowSplitAnyTokens, mma<MmaR64T128K64Wr64Wt32S2A2B1>},
};

constexpr RowSplitRoute kN4096K5120[]{
    {1, gemv<GemvR1W8K5120>},
    {8, sliced_k<SlicedR16T8W4S2>},
    {16, sliced_k<SlicedR32T16W4S2>},
    {64, sliced_k<SlicedR32T32W4S2>},
    {96, sliced_k<SlicedR32T32W4S1>},
    {128, sliced_k<SlicedR32T32W2S2>},
    {320, mma<MmaR32T32K64Wr16Wt16S3A3B2>},
    {kRowSplitAnyTokens, mma<MmaR64T128K64Wr64Wt32S2A2B1>},
};

constexpr RowSplitRoute kN5120K6144[]{
    {1, gemv<GemvR1W8K6144>},
    {4, sliced_k<SlicedR16T8Capacity4>},
    {8, sliced_k<SlicedR16T8W4S2>},
    {16, sliced_k<SlicedR16T16W4S2>},
    {64, sliced_k<SlicedR32T32W4S2>},
    {96, mma<MmaR32T32K128S2A2>},
    {128, sliced_k<SlicedR32T32W2S2>},
    {192, mma<MmaR32T64K64Wr16Wt32S3A3B2>},
    {kRowSplitAnyTokens, mma<MmaR64T128K64Wr64Wt32S2A2B1>},
};

constexpr RowSplitRoute kN6144K5120[]{
    {1, gemv<GemvR1W8K5120>},
    {4, sliced_k<SlicedR16T8Capacity4>},
    {8, sliced_k<SlicedR16T8W4S2>},
    {16, sliced_k<SlicedK5120T16>},
    {24, sliced_k<SlicedK5120T24>},
    {48, sliced_k<SlicedR32T32W4S1>},
    {64, mma<MmaR32T32K128S2A2>},
    {96, sliced_k<SlicedR32T32W4S1>},
    {192, mma<MmaR32T64K64Wr16Wt32S2A2B2>},
    {384, mma<MmaR64T128K64Wr64Wt32S2A2B1>},
    {640, mma<MmaR64T64K64Wr32Wt16S2A2B2>},
    {kRowSplitAnyTokens, mma<MmaR64T128K64Wr64Wt32S2A2B1>},
};

constexpr RowSplitRoute kN7168K5120[]{
    {1, gemv<GemvR1W8K5120>},
    {4, sliced_k<SlicedR16T8Capacity4>},
    {8, sliced_k<SlicedR16T8W4S2>},
    {16, sliced_k<SlicedR16T16W4S2>},
    {24, sliced_k<SlicedK5120T24>},
    {96, sliced_k<SlicedR32T32W4S1>},
    {112, mma<MmaR32T64K64Wr16Wt32S2A2B2>},
    {128, mma<MmaR64T48K64Wr16Wt16S2A2B2>},
    {192, mma<MmaR64T64K64Wr32Wt16S2A2B2>},
    {288, mma<MmaR64T96K64Wr32Wt16S2A2B1>},
    {384, mma<MmaR64T128K64Wr64Wt32S2A2B1>},
    {448, mma<MmaR64T64K64Wr32Wt16S2A2B2>},
    {576, mma<MmaR64T96K64Wr32Wt16S2A2B1>},
    {kRowSplitAnyTokens, mma<MmaR64T128K64Wr64Wt32S2A2B1>},
};

constexpr RowSplitRoute kN34816K5120[]{
    {1, gemv<GemvR1W8K5120>},
    {4, sliced_k<SlicedR16T8Capacity4>},
    {8, sliced_k<SlicedR32T8W4S2>},
    {16, sliced_k<SlicedR32T16W4S2>},
    {63, sliced_k<SlicedR32T32W4S1>},
    {64, mma<MmaR64T64K128S2A1>},
    {80, mma<MmaR64T80K64Wr16Wt40S2A2B1>},
    {96, mma<MmaR64T96K64Wr32Wt16S2A2B1>},
    {120, mma<MmaR64T120K64Wr16Wt120S2A2B1, MmaR64T120K64Wr32Wt24S2A2B1>},
    {128, mma<MmaR64T128K64Wr64Wt32S2A2B1>},
    {192, mma<MmaR64T96K64Wr32Wt16S2A2B1>},
    {224, mma<MmaR64T112K64Wr16Wt112S2A2B1, MmaR64T112K64Wr32Wt16S2A2B1>},
    {240, mma<MmaR64T120K64Wr16Wt120S2A2B1, MmaR64T120K64Wr32Wt24S2A2B1>},
    {256, mma<MmaR64T128K64Wr64Wt32S2A2B1>},
    {288, mma<MmaR64T96K64Wr32Wt16S2A2B1>},
    {kRowSplitAnyTokens, mma<MmaR64T128K64Wr64Wt32S2A2B1>},
};

constexpr RowSplitRoute kN131072K5120[]{
    {1, gemv<GemvR4W1>},
    {4, sliced_k<SlicedK5120T4>},
    {8, sliced_k<SlicedR32T8W4S2>},
    {16, sliced_k<SlicedR32T16W4S1>},
    {32, sliced_k<SlicedR32T32W4S1>},
    {64, mma<MmaR64T64K128S2A1>},
    {80, mma<MmaR64T80K64Wr16Wt40S2A2B1>},
    {96, mma<MmaR64T96K64Wr32Wt16S2A2B1>},
    {112, mma<MmaR64T112K64Wr16Wt112S2A2B1, MmaR64T112K64Wr32Wt16S2A2B1>},
    {kRowSplitAnyTokens, mma<MmaR64T128K64Wr64Wt32S2A2B1>},
};

constexpr RowSplitRoute kN3456K1152[]{
    {16, sliced_k<SlicedR32T16W4S2>},
    {64, sliced_k<SlicedR16T16W2S2>},
    {96, sliced_k<SlicedR32T32W2S2>},
    {128, mma<MmaR32T32K128S2A2>},
    {192, sliced_k<SlicedR32T32W2S2>},
    {256, mma<MmaR32T32K128S2A2>},
    {320, sliced_k<SlicedR32T32W2S2>},
    {384, mma<MmaR32T128K64S2A2>},
    {131072, mma<MmaR64T128K64Wr64Wt32S2A2B1>},
};

constexpr RowSplitRoute kN4304K1152[]{
    {16, sliced_k<SlicedR16T16W4S2>},
    {32, sliced_k<SlicedR16T32W4S2>},
    {64, sliced_k<SlicedR32T32W2S2>},
    {96, mma<MmaR32T32K128S2A2>},
    {384, sliced_k<SlicedR32T32W2S2>},
    {131072, mma<MmaR64T128K64Wr64Wt32S2A2B1>},
};

// clang-format on

constexpr RowSplitShape kShapes[]{
    {1024, 5120, kN1024K5120},
    {4096, 5120, kN4096K5120},
    {5120, 6144, kN5120K6144},
    {6144, 5120, kN6144K5120},
    {7168, 5120, kN7168K5120},
    {34816, 5120, kN34816K5120},
    {131072, 5120, kN131072K5120},
    // The GSQ-3 artifact's full Q4 output head reuses the 131072-row selection (row-generic
    // launchers), untuned on the RTX 5070 Ti.
    {248320, 5120, kN131072K5120},
    {124160, 5120, kN131072K5120}, // its tp 2 vocabulary half
    // The tp 2 output-row half of the [131072,5120] proposal head (--lm-head-draft with MTP): every
    // launcher computes each output row alone, so a half row equals the parent's row bit for bit.
    {65536, 5120, kN131072K5120},
    {3456, 1152, kN3456K1152, 4},
    {4304, 1152, kN4304K1152, 4},
};

} // namespace

std::span<const RowSplitShape> q4_linear_shapes() { return kShapes; }

} // namespace ninfer::ops::detail
