#pragma once

// The decode of mxfp4_e2m1_g32_ue8m0 (layout block_scale_k32_v1) to A16 operands, shared by the
// GPU kernels and the CPU executor of the relu² routed experts:
//   W[n,c] = e2m1(code[n,c]) * 2^(s[n,c/32] - 127) as a BF16 word,
// code[n,c] in the low nibble of byte c/2 of row n for even c, in the high nibble for odd c.
// The E2M1 code goes to BF16 by table, then s - 127 is added to the exponent field of the nonzero
// codes; +-0 stays +-0. For every admitted scale the result is the exact value of the weight.

#include <cstdint>

#if defined(__CUDACC__)
#    define NINFER_MXFP4_HD __host__ __device__
#else
#    define NINFER_MXFP4_HD
#endif

namespace ninfer::ops::mxfp4 {

// Admitted scale words: every nonzero weight is then a normal BF16 number, from
// 0.5 * 2^-125 = 2^-126 (code 1, s = 2) to 6 * 2^125 = 1.5 * 2^127 (code 7, s = 252). Below, the
// smallest codes would be BF16 subnormals; above, the largest would overflow; 255 is the MX NaN.
inline constexpr unsigned kScaleMin = 2;
inline constexpr unsigned kScaleMax = 252;

NINFER_MXFP4_HD constexpr bool scale_valid(unsigned s) { return s >= kScaleMin && s <= kScaleMax; }

// BF16 words of the E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6: byte m of kE2m1High is the high
// byte of magnitude m's word, byte m of kE2m1Low its low byte.
inline constexpr std::uint64_t kE2m1High = 0x404040403F3F3F00ULL;
inline constexpr std::uint64_t kE2m1Low  = 0xC0804000C0800000ULL;

// BF16 word of an E2M1 code (bit 3 the sign, bits 2-0 the magnitude index).
NINFER_MXFP4_HD constexpr std::uint16_t e2m1_bf16_bits(unsigned code) {
    const unsigned shift = 8U * (code & 7U);
    const auto high      = static_cast<unsigned>((kE2m1High >> shift) & 0xFFU);
    const auto low       = static_cast<unsigned>((kE2m1Low >> shift) & 0xFFU);
    return static_cast<std::uint16_t>(((code & 8U) << 12) | (high << 8) | low);
}

// BF16 word of e2m1(code) * 2^(s - 127) for scale_valid(s). The exponent field of a nonzero code
// stays in [1, 254], so the addition (modulo 2^16) never reaches the sign bit.
NINFER_MXFP4_HD constexpr std::uint16_t bf16_bits(unsigned code, unsigned s) {
    const unsigned word = e2m1_bf16_bits(code);
    return static_cast<std::uint16_t>((code & 7U) != 0 ? word + ((s - 127U) << 7) : word);
}

// Code of element c of a row of packed codes.
NINFER_MXFP4_HD constexpr unsigned code_at(const std::uint8_t* row, std::uint64_t c) {
    return (row[c / 2] >> (4 * (c & 1))) & 0xFU;
}

} // namespace ninfer::ops::mxfp4

#undef NINFER_MXFP4_HD
