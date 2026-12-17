#include "ops/linear/nvfp4/nvfp4_shape_families.cuh"

namespace ninfer::ops::detail {
const Nvfp4LinearShape kNvfp4N5120K6144 =
    nvfp4_output::shape_with_tma_decode<Nvfp4N5120K6144, Nvfp4GeometryId::N5120K6144>;
} // namespace ninfer::ops::detail
