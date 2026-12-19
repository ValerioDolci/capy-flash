#include "ops/linear/nvfp4/nvfp4_a4_tma_launch.h"
#include "ops/linear/nvfp4/nvfp4_a4_tma.cuh"

namespace ninfer::ops::detail {
namespace {
template <int K, CUtensorMapL2promotion Promotion = CU_TENSOR_MAP_L2_PROMOTION_NONE>
void launch(const Nvfp4A4Operands& p, __nv_bfloat16* output, cudaStream_t stream) {
    const LinearBf16Output y{output, p.rows};
    if (p.scale_layout == Nvfp4ScaleLayout::Tiled128)
        launch_nvfp4_a4_tma_mma<
            Nvfp4ScheduleInstance<Nvfp4A4TmaMmaSchedule<128, 4, 1, Promotion>, K>>(
            p, y, LinearIdentityEpilogue{}, stream);
    else
        launch_nvfp4_a4_tma_mma<
            Nvfp4ScheduleInstance<Nvfp4A4TmaMmaSchedule<256, 3, 1, Promotion>, K>>(
            p, y, LinearIdentityEpilogue{}, stream);
}
} // namespace

void launch_nvfp4_a4_tma_linear(Nvfp4GeometryId problem, const Nvfp4A4Operands& p,
                                __nv_bfloat16* output, cudaStream_t stream) {
    switch (problem) {
    case Nvfp4GeometryId::N14336K5120:
        launch<5120>(p, output, stream);
        return;
    case Nvfp4GeometryId::N16384K5120:
        launch<5120>(p, output, stream);
        return;
    case Nvfp4GeometryId::N34816K5120:
        launch<5120, CU_TENSOR_MAP_L2_PROMOTION_L2_128B>(p, output, stream);
        return;
    case Nvfp4GeometryId::N5120K6144:
        launch<6144>(p, output, stream);
        return;
    case Nvfp4GeometryId::N5120K17408:
        launch<17408>(p, output, stream);
        return;
    // The two-device shards keep their parent's TMA schedule: the [17408,5120] gate/up half the
    // [34816,5120] weight-code L2 promotion, the [5120,8704] and [5120,3072] input-column halves
    // the default of [5120,17408] and [5120,6144].
    case Nvfp4GeometryId::N17408K5120:
        launch<5120, CU_TENSOR_MAP_L2_PROMOTION_L2_128B>(p, output, stream);
        return;
    case Nvfp4GeometryId::N5120K8704:
        launch<8704>(p, output, stream);
        return;
    case Nvfp4GeometryId::N5120K3072:
        launch<3072>(p, output, stream);
        return;
    // The hidden-6656 FFN shards promote their weight codes to L2: one cold call at 96 columns
    // (128-column tiles) 131 -> 110 us on [19968,6656], 72 -> 57 us on [6656,9984]; no loss at the
    // 256-column tiles.
    case Nvfp4GeometryId::N19968K6656:
        launch<6656, CU_TENSOR_MAP_L2_PROMOTION_L2_128B>(p, output, stream);
        return;
    case Nvfp4GeometryId::N6656K9984:
        launch<9984, CU_TENSOR_MAP_L2_PROMOTION_L2_128B>(p, output, stream);
        return;
    }
    throw std::invalid_argument("NVFP4 TMA linear: unsupported geometry");
}
} // namespace ninfer::ops::detail
