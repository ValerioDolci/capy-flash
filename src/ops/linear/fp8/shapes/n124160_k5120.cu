#include "ops/linear/fp8/fp8_shape_families.cuh"

namespace ninfer::ops::detail {
// Two-device output-row half of the [248320,5120] vocabulary head: the fp8_head selection.
namespace {
bool uses_a8(std::int32_t, std::int32_t) { return false; }
} // namespace

const Fp8LinearShape kFp8N124160K5120{124160, 5120, fp8_head::launch_a16<Fp8N124160K5120>, nullptr,
                                      uses_a8};
} // namespace ninfer::ops::detail
