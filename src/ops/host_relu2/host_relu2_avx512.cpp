// AVX-512 BF16 kernels of HostRelu2Executor: the mxfp4 row decode (vpermw in the E2M1 word table
// with s - 127 added to the exponent of its nonzero words) and vdpbf16ps dots. Runs only after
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

// Word j of a block's 16 code bytes for the lanes 4j to 4j + 3.
constexpr std::array<std::uint16_t, 32> kRepeat = [] {
    std::array<std::uint16_t, 32> out{};
    for (unsigned c = 0; c < 32; ++c) { out[c] = static_cast<std::uint16_t>(c / 4); }
    return out;
}();

// s - 127 in the exponent field of a BF16 word.
constexpr std::array<std::int16_t, 256> kExponent = [] {
    std::array<std::int16_t, 256> out{};
    for (int s = 0; s < 256; ++s) {
        out[static_cast<std::size_t>(s)] = static_cast<std::int16_t>((s - 127) * 128);
    }
    return out;
}();

// The 32 exact BF16 weights of one block (16 code bytes, one scale word). Each lane takes the word
// that holds its code and shifts the code down to its low bits; vpermw reads the low five bits of a
// lane, and the table holds the 16 words twice, so the bits above the code do not matter.
struct BlockDecoder {
    __m512i table  = _mm512_loadu_si512(kWords.data());
    __m512i repeat = _mm512_loadu_si512(kRepeat.data());
    __m512i shifts = _mm512_set1_epi64(0x000C000800040000);

    __m512i operator()(const std::uint8_t* codes, std::uint8_t scale) const {
        constexpr __mmask32 kNonzero = 0xFEFEFEFEU; // all but the codes 0 and 8
        const __m128i bytes          = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes));
        const __m512i lanes  = _mm512_permutexvar_epi16(repeat, _mm512_castsi128_si512(bytes));
        const __m512i power  = _mm512_set1_epi16(kExponent[scale]);
        const __m512i scaled = _mm512_mask_add_epi16(table, kNonzero, table, power);
        return _mm512_permutexvar_epi16(_mm512_srlv_epi16(lanes, shifts), scaled);
    }
};

void decode_row(const std::uint8_t* codes, const std::uint8_t* scales, std::int32_t k,
                std::uint16_t* out) {
    const BlockDecoder decode;
    for (std::int32_t g = 0; g < k / 32; ++g) {
        _mm512_storeu_si512(out + 32 * g, decode(codes + 16 * g, scales[g]));
    }
}

__m512bh bh(const std::uint16_t* p) { return std::bit_cast<__m512bh>(_mm512_loadu_si512(p)); }

// The sum of the four accumulators and the fixed tree of _mm512_reduce_add_ps.
float horizontal(const __m512 (&acc)[4]) {
    return _mm512_reduce_add_ps(
        _mm512_add_ps(_mm512_add_ps(acc[0], acc[1]), _mm512_add_ps(acc[2], acc[3])));
}

// Four accumulators over 128-element steps, a final 32-element step each as needed, then
// horizontal().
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
    return horizontal(acc);
}

static_assert(HostRelu2Executor::kHidden % 128 == 0 && HostRelu2Executor::kIntermediate % 128 == 0,
              "row_dots_n reads whole groups of four blocks");

// decode_row and dot in one pass, the weights never leaving the registers: block g goes to
// accumulator g % 4, as in dot, so the products and the order of the sums are dot's.
template <int N>
void row_dots_n(const std::uint8_t* codes, const std::uint8_t* scales, std::int32_t k,
                const std::uint16_t* const* inputs, float* out) {
    const BlockDecoder decode;
    __m512 acc[N][4];
    for (int n = 0; n < N; ++n) {
        for (int s = 0; s < 4; ++s) { acc[n][s] = _mm512_setzero_ps(); }
    }
    for (std::int32_t g = 0; g < k / 32; g += 4) {
        for (int s = 0; s < 4; ++s) {
            const auto w = std::bit_cast<__m512bh>(decode(codes + 16 * (g + s), scales[g + s]));
            for (int n = 0; n < N; ++n) {
                acc[n][s] = _mm512_dpbf16_ps(acc[n][s], w, bh(inputs[n] + 32 * (g + s)));
            }
        }
    }
    for (int n = 0; n < N; ++n) { out[n] = horizontal(acc[n]); }
}

void row_dots(const std::uint8_t* codes, const std::uint8_t* scales, std::int32_t k,
              const std::uint16_t* const* inputs, std::int32_t n, float* out) {
    for (; n >= 4; n -= 4, inputs += 4, out += 4) { row_dots_n<4>(codes, scales, k, inputs, out); }
    if (n == 3) { row_dots_n<3>(codes, scales, k, inputs, out); }
    if (n == 2) { row_dots_n<2>(codes, scales, k, inputs, out); }
    if (n == 1) { row_dots_n<1>(codes, scales, k, inputs, out); }
}

constexpr HostRelu2Executor::Kernels kKernels{&decode_row, &dot, &row_dots, nullptr};

} // namespace
} // namespace detail::avx512

const HostRelu2Executor::Kernels& host_relu2_avx512_kernels() { return detail::avx512::kKernels; }

} // namespace ninfer::ops::host
