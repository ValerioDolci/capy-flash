// AVX2 kernels of HostRelu2Executor: the mxfp4 row decode (E2M1 word bytes by pshufb, then s - 127
// added to the exponent of the nonzero codes) and FP32 FMA dots of the widened BF16 operands (each
// product exact). Runs only after host_relu2_isa_supported(Avx2).
#include "ops/host_relu2/host_relu2_executor.h"
#include "ops/moe_relu2/mxfp4.h"

#include <immintrin.h>

#include <array>
#include <cstdint>
#include <cstring>

#pragma GCC target("avx2,fma")

namespace ninfer::ops::host {
namespace detail::avx2 {
namespace {

// Byte `shift / 8` of the BF16 word of each of the 16 E2M1 codes (sign included).
constexpr std::array<std::uint8_t, 16> word_bytes(int shift) {
    std::array<std::uint8_t, 16> out{};
    for (unsigned c = 0; c < 16; ++c) {
        out[c] = static_cast<std::uint8_t>(mxfp4::e2m1_bf16_bits(c) >> shift);
    }
    return out;
}

constexpr auto kLow  = word_bytes(0);
constexpr auto kHigh = word_bytes(8);

void decode_row(const std::uint8_t* codes, const std::uint8_t* scales, std::int32_t k,
                std::uint16_t* out) {
    const __m128i low      = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kLow.data()));
    const __m128i high     = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kHigh.data()));
    const __m128i nibble   = _mm_set1_epi8(0x0F);
    const __m256i exponent = _mm256_set1_epi16(0x7FFF);
    const __m256i zero     = _mm256_setzero_si256();
    for (std::int32_t g = 0; g < k / 32; ++g) {
        const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + 16 * g));
        const __m128i lo    = _mm_and_si128(bytes, nibble);
        const __m128i hi    = _mm_and_si128(_mm_srli_epi16(bytes, 4), nibble);
        const __m256i delta =
            _mm256_set1_epi16(static_cast<short>((static_cast<int>(scales[g]) - 127) * 128));
        // Elements 0..15, then 16..31 (element 2j is the low nibble of byte j).
        const __m128i halves[2] = {_mm_unpacklo_epi8(lo, hi), _mm_unpackhi_epi8(lo, hi)};
        for (int h = 0; h < 2; ++h) {
            const __m128i lb = _mm_shuffle_epi8(low, halves[h]);
            const __m128i hb = _mm_shuffle_epi8(high, halves[h]);
            __m256i words    = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_unpacklo_epi8(lb, hb)), _mm_unpackhi_epi8(lb, hb), 1);
            const __m256i is_zero = _mm256_cmpeq_epi16(_mm256_and_si256(words, exponent), zero);
            words                 = _mm256_add_epi16(words, _mm256_andnot_si256(is_zero, delta));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 32 * g + 16 * h), words);
        }
    }
}

__m256 widen(const std::uint16_t* p) {
    const __m128i words = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(words), 16));
}

// Four accumulators over 32-element steps, then ((0 + 1) + (2 + 3)) and a fixed horizontal sum.
float dot(const std::uint16_t* a, const std::uint16_t* b, std::int32_t k) {
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(),
                     _mm256_setzero_ps()};
    for (std::int32_t i = 0; i < k; i += 32) {
        for (int s = 0; s < 4; ++s) {
            acc[s] = _mm256_fmadd_ps(widen(a + i + 8 * s), widen(b + i + 8 * s), acc[s]);
        }
    }
    const __m256 sum  = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
    const __m128 quad = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    const __m128 pair = _mm_add_ps(quad, _mm_movehl_ps(quad, quad));
    return _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps(pair, pair, 1)));
}

constexpr HostRelu2Executor::Kernels kKernels{&decode_row, &dot};

} // namespace
} // namespace detail::avx2

const HostRelu2Executor::Kernels& host_relu2_avx2_kernels() { return detail::avx2::kKernels; }

} // namespace ninfer::ops::host
