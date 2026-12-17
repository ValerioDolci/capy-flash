#include "ops/linear/q8/q8_shape_families.cuh"

namespace ninfer::ops::detail {
template Q8Launch select_q8_fc<Q8N5120K10240>(std::int32_t);
} // namespace ninfer::ops::detail
