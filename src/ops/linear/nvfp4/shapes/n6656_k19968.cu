#include "ops/linear/nvfp4/nvfp4_untuned_shape.cuh"

namespace ninfer::ops::detail {
// Hidden 6656, FFN 19968: the one-device down projection.
const Nvfp4LinearShape kNvfp4N6656K19968 =
    nvfp4_untuned::shape_at<Nvfp4ShapeGeometry<6656, 19968>, nvfp4_untuned::NarrowRows>;
} // namespace ninfer::ops::detail
