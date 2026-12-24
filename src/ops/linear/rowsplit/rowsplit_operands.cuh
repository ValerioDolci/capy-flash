#pragma once

#include "core/tensor.h"
#include "core/weight.h"
#include "ops/linear/rowsplit/rowsplit_format.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {

template <class Format>
struct RowSplitLinearOperands {
    const __nv_bfloat16* x;
    const std::uint8_t* codes;
    const std::uint8_t* high; // null when the format has no high bits
    const std::uint8_t* scales;
    std::int32_t rows;
    std::int32_t k;
    std::int32_t tokens;
    std::int32_t padded_k;
};

template <class Format>
RowSplitLinearOperands<Format> rowsplit_linear_operands(const Tensor& x, const Weight& weight) {
    return {static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.qhigh),
            static_cast<const std::uint8_t*>(weight.scales),
            weight.n,
            weight.k,
            x.ne[1],
            weight.padded_shape[1]};
}

// Private template domain. Public shape admission remains in the format's dispatch.
template <class Format>
void validate_rowsplit_operands(const RowSplitLinearOperands<Format>& operands) {
    const auto aligned = [](const void* pointer, std::uintptr_t alignment) {
        return pointer && (reinterpret_cast<std::uintptr_t>(pointer) % alignment) == 0;
    };
    if (operands.rows <= 0 || operands.tokens <= 0 || operands.k <= 0 ||
        (!Format::kPartialGroups && operands.k % 128 != 0) || operands.padded_k < operands.k ||
        operands.padded_k % 128 != 0) {
        throw std::invalid_argument("row-split templates require positive N/K/T, padded K aligned "
                                    "to 128 and, for Q4 and Q6, K aligned to 128");
    }
    if (!aligned(operands.x, 16) || !aligned(operands.codes, 16) ||
        (Format::kHighBytesPerGroup != 0 && !aligned(operands.high, 16)) ||
        !aligned(operands.scales, 4)) {
        throw std::invalid_argument(
            "row-split templates require aligned activation and weight planes");
    }
}

} // namespace ninfer::ops::detail
