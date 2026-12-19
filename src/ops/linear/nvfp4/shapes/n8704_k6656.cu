#include "ops/linear/nvfp4/nvfp4_untuned_shape.cuh"

namespace ninfer::ops::detail {
// Hidden 6656, 32/2 query/key-value heads of 128: the one-device q|k|v|gate attention input.
const Nvfp4LinearShape kNvfp4N8704K6656 =
    nvfp4_untuned::shape_at<Nvfp4ShapeGeometry<8704, 6656>, nvfp4_untuned::WideRows>;
} // namespace ninfer::ops::detail
