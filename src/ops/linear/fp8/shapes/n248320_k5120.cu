#include "ops/linear/fp8/fp8_shape_families.cuh"

namespace ninfer::ops::detail {
namespace {
bool uses_a8(std::int32_t, std::int32_t) { return false; }
} // namespace

const Fp8LinearShape kFp8N248320K5120{248320, 5120, fp8_head::launch_a16<Fp8N248320K5120>, nullptr,
                                      uses_a8};
} // namespace ninfer::ops::detail
