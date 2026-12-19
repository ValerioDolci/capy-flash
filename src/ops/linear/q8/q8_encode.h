#pragma once

// BF16 rows -> Q8_G32_FP16 (RowSplit, K a multiple of 128 so no column padding). Per 32 columns the
// FP16 scale is min(amax / 127, 65504) rounded to nearest and the codes are
// round-to-nearest-even(x / scale) clamped to [-127, 127] (0 for a group whose scale is 0); a group
// past the FP16 scale's range saturates instead of overflowing.

#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// codes: [rows, k] int8, scales: [rows, k / 32] FP16, both row-major. Asynchronous on `stream`.
void q8_encode_bf16_rows(const void* source, void* codes, void* scales, std::int32_t rows,
                         std::int32_t k, cudaStream_t stream);

// Re-encodes the device-resident row-major BF16 matrix `bf16` in place and returns its Q8 Weight:
// the codes plane at the start of its bytes, the FP16 scale plane after it (256-byte aligned).
// Synchronous, on the weight's device (the current device is restored). The BF16 values are gone
// afterwards and the bytes past the planes stay allocated: call it once per weight, and read the
// bytes only through the returned Weight. Throws std::invalid_argument when `bf16` is not such a
// matrix with K a multiple of 128.
[[nodiscard]] Weight q8_reencode_bf16_weight_in_place(const Weight& bf16);

} // namespace ninfer::ops::detail
