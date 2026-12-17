#include "ops/linear/fp8/fp8_shape_families.cuh"

namespace ninfer::ops::detail {
namespace {
using namespace fp8_output;

bool uses_a8(std::int32_t, std::int32_t max_tokens) { return max_tokens >= 17; }

std::size_t partial_capacity_bytes(std::int32_t max_tokens) {
    if (max_tokens > 768) return Bulk::kPartialBytes;
    return max_tokens > 192 ? MidBulk::kPartialBytes : 0;
}
} // namespace

const Fp8LinearShape kFp8N5120K6144{5120,
                                    6144,
                                    fp8_output::launch_a16<Fp8N5120K6144>,
                                    fp8_output::launch_a8<Fp8N5120K6144>,
                                    uses_a8,
                                    partial_capacity_bytes};
} // namespace ninfer::ops::detail
