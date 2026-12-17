#include "ops/linear/fp8/fp8_geometry.h"
#include "ops/linear/fp8/fp8_shape_families.cuh"

namespace ninfer::ops::detail {
// Two-device input-column half of [5120,6144]: the fp8_output selection. Its A8 floor is the fused
// residual projection's (fp8_linear_add_plan.cpp), not the parent linear()'s: at tp 2 rank 1 runs
// this linear() and rank 0 runs linear_add over the other half of the same row-parallel
// projection, so the two ranks take the same activation route at every width.
namespace {
using namespace fp8_output;

bool uses_a8(std::int32_t, std::int32_t max_tokens) {
    return max_tokens >= kFp8OutputFamilyFirstA8Tokens;
}

std::size_t partial_capacity_bytes(std::int32_t max_tokens) {
    if (max_tokens > 768) return Bulk::kPartialBytes;
    return max_tokens > 192 ? MidBulk::kPartialBytes : 0;
}
} // namespace

const Fp8LinearShape kFp8N5120K3072{5120,
                                    3072,
                                    fp8_output::launch_a16<Fp8N5120K3072>,
                                    fp8_output::launch_a8<Fp8N5120K3072>,
                                    uses_a8,
                                    partial_capacity_bytes};
} // namespace ninfer::ops::detail
