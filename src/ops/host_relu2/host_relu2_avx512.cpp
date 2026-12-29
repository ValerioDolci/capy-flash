// AVX-512 BF16 kernels of HostRelu2Executor: mxfp4 weights decoded in the registers (vpermw in the
// E2M1 word table) into vdpbf16ps. Runs only after host_relu2_isa_supported(Avx512Bf16).
#include "ops/host_relu2/host_relu2_executor.h"
#include "ops/moe_relu2/mxfp4.h"
#include "ops/moe_relu2/neuron_major.h"

#include <immintrin.h>

#include <array>
#include <bit>
#include <cstddef>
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

// The 32 weights of one block (16 code bytes) as BF16 words. Each lane takes the word that holds
// its code and shifts the code down to its low bits; vpermw reads the low five bits of a lane, and
// the table holds the 16 words twice, so the bits above the code do not matter.
struct BlockDecoder {
    __m512i table  = _mm512_loadu_si512(kWords.data());
    __m512i repeat = _mm512_loadu_si512(kRepeat.data());
    __m512i shifts = _mm512_set1_epi64(0x000C000800040000);

    // Declared: before GCC 15 an implicit constructor does not take the target of the pragma.
    BlockDecoder() {}

    __m512i indices(const std::uint8_t* codes) const {
        const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes));
        const __m512i lanes = _mm512_permutexvar_epi16(repeat, _mm512_castsi128_si512(bytes));
        return _mm512_srlv_epi16(lanes, shifts);
    }

    // The E2M1 values alone.
    __m512i unscaled(const std::uint8_t* codes) const {
        return _mm512_permutexvar_epi16(indices(codes), table);
    }

    // The exact weights: s - 127 added to the exponent of the nonzero words.
    __m512i scaled(const std::uint8_t* codes, std::uint8_t scale) const {
        constexpr __mmask32 kNonzero = 0xFEFEFEFEU; // all but the codes 0 and 8
        const __m512i power          = _mm512_set1_epi16(kExponent[scale]);
        return _mm512_permutexvar_epi16(indices(codes),
                                        _mm512_mask_add_epi16(table, kNonzero, table, power));
    }
};

static_assert(HostRelu2Executor::kHidden % 128 == 0, "row_dots_n reads groups of four blocks");

// Block g goes to accumulator g % 4; their sum is then reduced in the fixed tree of
// _mm512_reduce_add_ps.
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
            const auto w = (__m512bh)decode.scaled(codes + 16 * (g + s), scales[g + s]);
            for (int n = 0; n < N; ++n) {
                const auto x = (__m512bh)_mm512_loadu_si512(inputs[n] + 32 * (g + s));
                acc[n][s]    = _mm512_dpbf16_ps(acc[n][s], w, x);
            }
        }
    }
    for (int n = 0; n < N; ++n) {
        out[n] = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(acc[n][0], acc[n][1]),
                                                    _mm512_add_ps(acc[n][2], acc[n][3])));
    }
}

void row_dots(const std::uint8_t* codes, const std::uint8_t* scales, std::int32_t k,
              const std::uint16_t* const* inputs, std::int32_t n, float* out) {
    for (; n >= 4; n -= 4, inputs += 4, out += 4) { row_dots_n<4>(codes, scales, k, inputs, out); }
    if (n == 3) { row_dots_n<3>(codes, scales, k, inputs, out); }
    if (n == 2) { row_dots_n<2>(codes, scales, k, inputs, out); }
    if (n == 1) { row_dots_n<1>(codes, scales, k, inputs, out); }
}

// The active neurons two by two, the lower one in the odd words: vdpbf16ps adds the product of the
// odd words, then that of the even ones, so a lane adds its neurons in ascending order. The
// unpacks interleave the words of two neurons and leave the outputs in the order of scale_word().
template <int N>
void group_outputs_n(const std::uint8_t* codes, const std::uint8_t* scales, std::uint32_t active,
                     const std::uint16_t (*h)[32], float* const* out) {
    std::array<const std::uint8_t*, 32> neurons;
    std::uint32_t pairs[N][16] = {};
    std::size_t count          = 0;
    for (std::uint32_t m = active; m != 0; m &= m - 1, ++count) {
        const int i    = std::countr_zero(m);
        neurons[count] = codes + i * neuron_major::kNeuronBytes;
        for (int n = 0; n < N; ++n) {
            pairs[n][count / 2] |= std::uint32_t{h[n][i]} << (count % 2 == 0 ? 16 : 0);
        }
    }
    const BlockDecoder decode;
    const auto power = [](const std::uint8_t* s) { // 2^(s - 127)
        const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
        return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(bytes), 23));
    };
    for (std::int32_t b = 0; b < neuron_major::kOutputs; b += 32) {
        __m512 low[N], high[N];
        for (int n = 0; n < N; ++n) { low[n] = high[n] = _mm512_setzero_ps(); }
        for (std::size_t i = 0; i < count; i += 2) {
            const __m512i first = decode.unscaled(neurons[i] + b / 2);
            const __m512i second =
                i + 1 < count ? decode.unscaled(neurons[i + 1] + b / 2) : _mm512_setzero_si512();
            const auto lo = (__m512bh)_mm512_unpacklo_epi16(second, first);
            const auto hi = (__m512bh)_mm512_unpackhi_epi16(second, first);
            for (int n = 0; n < N; ++n) {
                const auto pair = (__m512bh)_mm512_set1_epi32(static_cast<int>(pairs[n][i / 2]));
                low[n]          = _mm512_dpbf16_ps(low[n], lo, pair);
                high[n]         = _mm512_dpbf16_ps(high[n], hi, pair);
            }
        }
        const __m512 low_power = power(scales + b), high_power = power(scales + b + 16);
        for (int n = 0; n < N; ++n) {
            float* o = out[n] + b;
            _mm512_storeu_ps(o, _mm512_fmadd_ps(low[n], low_power, _mm512_loadu_ps(o)));
            _mm512_storeu_ps(o + 16, _mm512_fmadd_ps(high[n], high_power, _mm512_loadu_ps(o + 16)));
        }
    }
}

void group_outputs(const std::uint8_t* codes, const std::uint8_t* scales, std::uint32_t active,
                   const std::uint16_t (*h)[32], std::int32_t n, float* const* out) {
    for (; n >= 4; n -= 4, h += 4, out += 4) { group_outputs_n<4>(codes, scales, active, h, out); }
    if (n == 3) { group_outputs_n<3>(codes, scales, active, h, out); }
    if (n == 2) { group_outputs_n<2>(codes, scales, active, h, out); }
    if (n == 1) { group_outputs_n<1>(codes, scales, active, h, out); }
}

constexpr HostRelu2Executor::Kernels kKernels{
    .row_dots = &row_dots, .row_dots_f32 = nullptr, .group_outputs = &group_outputs};

} // namespace
} // namespace detail::avx512

const HostRelu2Executor::Kernels& host_relu2_avx512_kernels() { return detail::avx512::kKernels; }

} // namespace ninfer::ops::host
