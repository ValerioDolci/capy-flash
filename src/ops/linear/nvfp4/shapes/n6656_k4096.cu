#include "ops/linear/nvfp4/nvfp4_untuned_shape.cuh"

namespace ninfer::ops::detail {
// Hidden 6656: the one-device attention output (32 query heads of 128 input columns).
const Nvfp4LinearShape kNvfp4N6656K4096 =
    nvfp4_untuned::shape_at<Nvfp4ShapeGeometry<6656, 4096>, nvfp4_untuned::NarrowRows>;
} // namespace ninfer::ops::detail
