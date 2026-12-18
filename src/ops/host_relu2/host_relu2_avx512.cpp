// AVX-512 BF16 kernels of HostRelu2Executor: the mxfp4 row decode (E2M1 word table by vpermw,
// then s - 127 added to the exponent of the nonzero codes) and vdpbf16ps dots. Runs only after
// host_relu2_isa_supported(Avx512Bf16).
#include "ops/host_relu2/host_relu2_executor.h"
#include "ops/moe_relu2/mxfp4.h"

#include <immintrin.h>

#include <array>
#include <bit>
#include <cstdint>

#pragma GCC target("avx2,fma,avx512f,avx512bw,avx512vl,avx512bf16")

namespace ninfer::ops::host {
namespace detail::avx512 {
namespace {

// The BF16 words of the 16 E2M1 codes, sign included, twice (words 0..31 of a zmm).
constexpr std::array<std::uint16_t, 32> kWords = [] {
    std::array<std::uint16_t, 32> out{};
    for (unsigned c = 0; c < 32; ++c) { out[c] = mxfp4::e2m1_bf16_bits(c & 15U); }
    return out;
}();

void decode_row(const std::uint8_t* codes, const std::uint8_t* scales, std::int32_t k,
                std::uint16_t* out) {
    const __m512i table    = _mm512_loadu_si512(kWords.data());
    const __m128i nibble   = _mm_set1_epi8(0x0F);
    const __m512i exponent = _mm512_set1_epi16(0x7FFF);
    for (std::int32_t g = 0; g < k / 32; ++g) {
        const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + 16 * g));
        const __m128i lo    = _mm_and_si128(bytes, nibble);
        const __m128i hi    = _mm_and_si128(_mm_srli_epi16(bytes, 4), nibble);
        // Element 2j is the low nibble of byte j, 2j + 1 the high one.
        const __m256i elements = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_unpacklo_epi8(lo, hi)), _mm_unpackhi_epi8(lo, hi), 1);
        __m512i words           = _mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(elements), table);
        const __mmask32 nonzero = _mm512_test_epi16_mask(words, exponent);
        const __m512i delta =
            _mm512_set1_epi16(static_cast<short>((static_cast<int>(scales[g]) - 127) * 128));
        words = _mm512_mask_add_epi16(words, nonzero, words, delta);
        _mm512_storeu_si512(out + 32 * g, words);
    }
}

__m512bh bh(const std::uint16_t* p) { return std::bit_cast<__m512bh>(_mm512_loadu_si512(p)); }

// Four accumulators over 128-element steps, a final 32-element step each as needed, then the sum
// of the four and the fixed tree of _mm512_reduce_add_ps.
float dot(const std::uint16_t* a, const std::uint16_t* b, std::int32_t k) {
    __m512 acc[4]  = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
                      _mm512_setzero_ps()};
    std::int32_t i = 0;
    for (; i + 128 <= k; i += 128) {
        for (int s = 0; s < 4; ++s) {
            acc[s] = _mm512_dpbf16_ps(acc[s], bh(a + i + 32 * s), bh(b + i + 32 * s));
        }
    }
    for (int s = 0; i < k; i += 32, ++s) {
        acc[s] = _mm512_dpbf16_ps(acc[s], bh(a + i), bh(b + i));
    }
    return _mm512_reduce_add_ps(
        _mm512_add_ps(_mm512_add_ps(acc[0], acc[1]), _mm512_add_ps(acc[2], acc[3])));
}

constexpr HostRelu2Executor::Kernels kKernels{&decode_row, &dot};

} // namespace
} // namespace detail::avx512

const HostRelu2Executor::Kernels& host_relu2_avx512_kernels() { return detail::avx512::kKernels; }

} // namespace ninfer::ops::host
