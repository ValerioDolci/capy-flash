#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

// A BF16 matrix in 12 bits a weight, without loss: the planes take its place in device memory.
//
// Row v keeps E[v], the largest exponent field in 1..253 of its words (127 without any), as
// scale = 2^(E - 127). A word whose field is one of E - 14 .. E is stored as its sign, the 4-bit
// code field - E + 15 and its 7 mantissa bits: sign, code and the upper 3 mantissa bits make a byte
// of the high plane, the lower 4 a half byte of the low plane. Code 0 marks every other word. Its
// remaining 8 bits are 0 for +0; every other such word (-0, subnormal, small beside the row's
// largest, infinite, NaN) is an exception, listed whole.
//
// The high plane alone gives a weight to within half of its last bit. The order inside a row is
// private to the kernels (ops/common/split_bf16.cuh).
struct SplitBf16Row {
    float scale;              // 2^(E - 127)
    std::uint32_t exceptions; // index of the row's first exception in the list
};

struct SplitBf16 {
    const std::uint8_t* high        = nullptr; // [n, k], 16-byte aligned
    const std::uint8_t* low         = nullptr; // [n, k / 2], 16-byte aligned
    const SplitBf16Row* rows        = nullptr; // [n]
    const std::uint32_t* exceptions = nullptr; // the list of the whole matrix, after a word of the
                                               // kernels: 0 between two calls
    std::int32_t n = 0;
    std::int32_t k = 0;

    // Rows [first, first + count). They share the whole matrix's list and the kernels' word before
    // it: no two calls at a time on slices of one matrix, nor on a slice and the matrix.
    [[nodiscard]] SplitBf16 slice(std::int32_t first, std::int32_t count) const {
        const std::ptrdiff_t weights = static_cast<std::ptrdiff_t>(first) * k;
        return {high + weights, low + weights / 2, rows + first, exceptions, count, k};
    }
};

inline constexpr std::int32_t kSplitBf16MaxK = 8192;

// Device bytes of the planes of an [n, k] matrix with `exceptions` of them in the list.
[[nodiscard]] std::size_t split_bf16_bytes(std::int64_t n, std::int64_t k, std::int64_t exceptions);

/**
 * Op: split BF16 planes of a BF16 matrix
 *
 * Math / indexing (v < N = weight.n, k < K = weight.k):
 *   split_bf16_measure: rows[v] = {scale of row v, exceptions of the rows before v}; returns the
 *     number of exceptions of the matrix.
 *   split_bf16_pack: the planes above of `weight` in `storage`, and their view.
 *
 * Supported domain:
 *   weight a contiguous BF16 payload of N rows of K (QType::BF16), any bit patterns; K a multiple
 *   of 256 up to kSplitBf16MaxK; at most 2^32 - 1 exceptions. rows a device array [N]; for pack, as
 *   measure wrote it.
 *
 * Numeric:
 *   Exact.
 *
 * Effects:
 *   measure writes rows; pack writes split_bf16_bytes(N, K, exceptions) bytes at `storage`
 *   (256-byte aligned) and keeps no reference to weight or rows.
 *
 * Workspace:
 *   None on the device; measure sums the counts on the host.
 *
 * Execution:
 *   Load time only: synchronous on the current device, not capturable.
 */
[[nodiscard]] std::int64_t split_bf16_measure(const Weight& weight, SplitBf16Row* rows);
[[nodiscard]] SplitBf16 split_bf16_pack(const Weight& weight, const SplitBf16Row* rows,
                                        void* storage);

/**
 * Op: BF16 words of a split BF16 matrix
 *
 *   out[k,v] = the BF16 word (v,k) that was packed, bit for bit; out contiguous BF16 [K,N],
 *   16-byte aligned, no overlap with the planes. Stream ordered, CUDA Graph capturable, no
 *   workspace.
 */
void split_bf16_unpack(const SplitBf16& weight, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops
