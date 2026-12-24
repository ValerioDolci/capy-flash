#include "ops/linear/q5/q5_instances.cuh"
#include "ops/linear/q5/q5_direct_simt_launch.cuh"
#include "ops/linear/rowsplit/rowsplit_linear.cuh"

namespace ninfer::ops::detail {
namespace {

using namespace q5_instances;
using rowsplit_linear::mma;
using rowsplit_linear::sliced_k;

template <class Schedule>
void direct_simt(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q5_a16_direct_simt<Schedule>(rowsplit_linear_operands<Q5RowSplit>(x, weight),
                                        rowsplit_linear::output(out), LinearIdentityEpilogue{},
                                        stream);
}

// The tables name the widest T of each instance, selected with complete-Op cold CUDA Graph
// measurements on RTX 5090.
// clang-format off: one route per line

constexpr RowSplitRoute kN1024K5120[]{
    {1, direct_simt<DirectR1T1W4K5120>},
    {8, direct_simt<DirectR2T4W2G8B4>},
    {16, sliced_k<SlicedR16T8W4S2>},
    {32, sliced_k<SlicedR16T16W4S2>},
    {64, sliced_k<SlicedR16T32W4S2>},
    {80, sliced_k<SlicedR16T16W4S2>},
    {112, sliced_k<SlicedR32T24W4S2Pairwise>},
    {160, sliced_k<SlicedR32T32W4S2>},
    {480, sliced_k<SlicedR32T32W4S1>},
    {640, sliced_k<SlicedR32T64W2S2>},
    {768, sliced_k<SlicedR32T32W4S1>},
    {1280, mma<MmaR32T128>},
    {1344, sliced_k<SlicedR32T64W2S1>},
    {kRowSplitAnyTokens, mma<MmaR64T128>},
};

constexpr RowSplitRoute kN6144K5120[]{
    {1, direct_simt<DirectR1T1W4K5120>},
    {2, direct_simt<DirectR1T2W4K5120>},
    {3, direct_simt<DirectR1T3W4K5120>},
    {4, sliced_k<SlicedR16T8Capacity4>},
    {8, sliced_k<SlicedR16T8W4S2>},
    {16, sliced_k<SlicedR16T16W4S2>},
    {24, sliced_k<SlicedR16T24W4S2>},
    {32, sliced_k<SlicedR32T16W4S2>},
    {160, sliced_k<SlicedR32T32W4S1>},
    {192, sliced_k<SlicedR32T64W2S1>},
    {384, mma<MmaR64T128>},
    {448, sliced_k<SlicedR32T64W2S1>},
    {672, mma<MmaR64T96K128S1A1>},
    {kRowSplitAnyTokens, mma<MmaR64T128>},
};

constexpr RowSplitRoute kN7168K5120[]{
    {1, direct_simt<DirectR1T1W4K5120>},
    {2, direct_simt<DirectR1T2W4K5120>},
    {4, sliced_k<SlicedR16T8Capacity4>},
    {8, sliced_k<SlicedR16T8W4S2>},
    {16, sliced_k<SlicedR16T16W4S2>},
    {24, sliced_k<SlicedR16T24W4S2>},
    {32, sliced_k<SlicedR32T16W4S2>},
    {96, sliced_k<SlicedR32T32W4S1>},
    {128, mma<MmaR32T128>},
    {192, sliced_k<SlicedR32T64W2S1>},
    {384, mma<MmaR64T128>},
    {576, mma<MmaR64T96K128S1A1>},
    {kRowSplitAnyTokens, mma<MmaR64T128>},
};

constexpr RowSplitRoute kN5120K6144[]{
    {1, direct_simt<DirectR1T1W4K6144>},
    {2, direct_simt<DirectR1T2W2K6144>},
    {3, direct_simt<DirectR1T3W2K6144>},
    {4, sliced_k<SlicedR16T8Capacity4>},
    {8, sliced_k<SlicedR16T8W4S2>},
    {16, sliced_k<SlicedR16T16W4S2>},
    {32, sliced_k<SlicedR32T32W4S2>},
    {48, sliced_k<SlicedR32T24W4S2Pairwise>},
    {64, sliced_k<SlicedR32T32W4S2>},
    {128, sliced_k<SlicedR32T32W4S1>},
    {160, sliced_k<SlicedR32T64W2S1>},
    {256, mma<MmaR32T128>},
    {kRowSplitAnyTokens, mma<MmaR64T128>},
};

constexpr RowSplitRoute kN5120K17408[]{
    {1, direct_simt<DirectR1T1W4K17408>},
    {2, direct_simt<DirectR1T2W2K17408>},
    {3, direct_simt<DirectR1T3W2K17408>},
    {4, direct_simt<DirectR1T4W2K17408>},
    {8, sliced_k<SlicedR16T8W4S2>},
    {16, sliced_k<SlicedR16T16W4S2>},
    {24, sliced_k<SlicedR32T24W4S2Pairwise>},
    {32, sliced_k<SlicedR32T32W4S2>},
    {48, sliced_k<SlicedR32T24W4S2Pairwise>},
    {128, sliced_k<SlicedR32T32W4S1>},
    {160, sliced_k<SlicedR32T64W2S1>},
    {256, mma<MmaR32T128>},
    {kRowSplitAnyTokens, mma<MmaR64T128>},
};

constexpr RowSplitRoute kN1152K1152[]{
    {8, direct_simt<DirectR2T4W2G8B4>},
    {64, sliced_k<SlicedR16T16W4S2>},
    {128, sliced_k<SlicedR16T16W2S2>},
    {576, sliced_k<SlicedR32T32W2S2>},
    {1152, mma<MmaR32T128>},
    {131072, mma<MmaR64T128>},
};

constexpr RowSplitRoute kN1152K4304[]{
    {4, direct_simt<DirectR2T4W4G4B4>},
    {8, direct_simt<DirectR2T4W2G8B4>},
    {32, sliced_k<SlicedR16T16W4S2>},
    {48, sliced_k<SlicedR16T24W4S2>},
    {64, sliced_k<SlicedR16T32W4S2>},
    {96, sliced_k<SlicedR32T24W4S2Pairwise>},
    {288, sliced_k<SlicedR32T32W4S2>},
    {448, sliced_k<SlicedR32T32W4S1>},
    {576, sliced_k<SlicedR32T64W2S2>},
    {672, sliced_k<SlicedR32T32W4S1>},
    {1152, mma<MmaR32T128>},
    {1536, mma<MmaR64T96K128S1A1>},
    {131072, mma<MmaR64T128>},
};

// clang-format on

constexpr RowSplitShape kShapes[]{
    {1024, 5120, kN1024K5120},    {6144, 5120, kN6144K5120},   {7168, 5120, kN7168K5120},
    {5120, 6144, kN5120K6144},    {5120, 17408, kN5120K17408}, {1152, 1152, kN1152K1152, 4},
    {1152, 4304, kN1152K4304, 4},
};

} // namespace

std::span<const RowSplitShape> q5_linear_shapes() { return kShapes; }

} // namespace ninfer::ops::detail
