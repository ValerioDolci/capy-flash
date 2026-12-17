#include "ops/linear/nvfp4/nvfp4_shape_families.cuh"

namespace ninfer::ops::detail {
const Nvfp4LinearShape kNvfp4N5120K3072 =
    nvfp4_output::shape_with_tma_decode<Nvfp4N5120K3072, Nvfp4GeometryId::N5120K3072>;
} // namespace ninfer::ops::detail
