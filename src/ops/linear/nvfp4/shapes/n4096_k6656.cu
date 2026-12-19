#include "ops/linear/nvfp4/nvfp4_untuned_shape.cuh"

namespace ninfer::ops::detail {
// Hidden 6656: the one-device 32-head query projection.
const Nvfp4LinearShape kNvfp4N4096K6656 =
    nvfp4_untuned::shape_at<Nvfp4ShapeGeometry<4096, 6656>, nvfp4_untuned::WideRows>;
} // namespace ninfer::ops::detail
