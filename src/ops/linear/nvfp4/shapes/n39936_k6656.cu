#include "ops/linear/nvfp4/nvfp4_untuned_shape.cuh"

namespace ninfer::ops::detail {
// Hidden 6656, FFN 19968: the one-device gate|up.
const Nvfp4LinearShape kNvfp4N39936K6656 =
    nvfp4_untuned::shape_at<Nvfp4ShapeGeometry<39936, 6656>, nvfp4_untuned::WideRows>;
} // namespace ninfer::ops::detail
