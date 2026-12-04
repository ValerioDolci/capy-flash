#pragma once

#include "core/weight.h"
#include "core/tensor.h"

#include <cstdint>

namespace ninfer::ops::detail {

struct Fp8WeightGeometry {
    std::uint64_t code_plane_bytes;
    std::uint64_t scale_plane_offset;
    std::uint64_t scale_plane_bytes;
    std::uint64_t required_payload_bytes;
};

Fp8WeightGeometry validate_fp8_weight(const Weight& weight, const char* operation);
// A block of rows of a row-scaled FP8 matrix whose code and scale planes may live anywhere (a row
// view of a stored matrix or rows copied into planes of their own): the metadata and plane
// alignment of validate_fp8_weight, without the single-payload placement.
void validate_fp8_row_block(const Weight& weight, const char* operation);

} // namespace ninfer::ops::detail
