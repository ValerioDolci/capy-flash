#pragma once

// Neuron-major W2 (ops/moe_relu2/neuron_major.h) in registers: the 8 x 8 blocks of codes that the
// tensor-core tiles need by rows.

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail::relu2 {

// The bytes of four words as four words: y[i] holds byte i of a, b, c, d.
__device__ __forceinline__ void transpose_bytes(std::uint32_t a, std::uint32_t b, std::uint32_t c,
                                                std::uint32_t d, std::uint32_t (&y)[4]) {
    const std::uint32_t ab_low  = __byte_perm(a, b, 0x5140);
    const std::uint32_t ab_high = __byte_perm(a, b, 0x7362);
    const std::uint32_t cd_low  = __byte_perm(c, d, 0x5140);
    const std::uint32_t cd_high = __byte_perm(c, d, 0x7362);
    y[0]                        = __byte_perm(ab_low, cd_low, 0x5410);
    y[1]                        = __byte_perm(ab_low, cd_low, 0x7632);
    y[2]                        = __byte_perm(ab_high, cd_high, 0x5410);
    y[3]                        = __byte_perm(ab_high, cd_high, 0x7632);
}

// neuron[n] holds the codes of outputs 8a .. 8a + 7 of neuron 8b + n; row[r] those of neurons
// 8b .. 8b + 7 at output 8a + r.
__device__ __forceinline__ void code_rows(const std::uint32_t (&neuron)[8],
                                          std::uint32_t (&row)[8]) {
    std::uint32_t even[4], odd[4]; // a byte: one output of two neurons
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const std::uint32_t x = neuron[2 * p], y = neuron[2 * p + 1];
        even[p] = (x & 0x0F0F0F0FU) | ((y << 4) & 0xF0F0F0F0U);
        odd[p]  = ((x >> 4) & 0x0F0F0F0FU) | (y & 0xF0F0F0F0U);
    }
    std::uint32_t e[4], o[4];
    transpose_bytes(even[0], even[1], even[2], even[3], e);
    transpose_bytes(odd[0], odd[1], odd[2], odd[3], o);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        row[2 * i]     = e[i];
        row[2 * i + 1] = o[i];
    }
}

} // namespace ninfer::ops::detail::relu2
