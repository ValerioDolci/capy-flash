// AVX2 kernels of HostRelu2Executor: mxfp4 weights decoded in the registers to FP32 (the low three
// bits of a code index the eight E2M1 magnitudes, its bit 3 is the sign) into FMAs, each product
// exact. Runs only after host_relu2_isa_supported(Avx2).
#include "ops/host_relu2/host_relu2_executor.h"
#include "ops/moe_relu2/mxfp4.h"
#include "ops/moe_relu2/neuron_major.h"

#include <immintrin.h>

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>

#pragma GCC target("avx2,fma")

namespace ninfer::ops::host {
namespace detail::avx2 {
namespace {

__m256 magnitudes() {
    alignas(32) std::array<std::uint32_t, 8> bits{};
    for (unsigned c = 0; c < 8; ++c) { bits[c] = std::uint32_t{mxfp4::e2m1_bf16_bits(c)} << 16; }
    return _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(bits.data())));
}

// 2^(s - 127).
__m256 power(__m256i s) { return _mm256_castsi256_ps(_mm256_slli_epi32(s, 23)); }

// Lane i's code sits at bits [4 j, 4 j + 4) of its dword of `nibbles`: `right` = 4 j brings it to
// the low bits, `left` = 28 - 4 j its sign to bit 31.
__m256 weights(__m256 table, __m256i nibbles, __m256i right, __m256i left) {
    const __m256 magnitude = _mm256_permutevar8x32_ps(table, _mm256_srlv_epi32(nibbles, right));
    const __m256 signs =
        _mm256_and_ps(_mm256_set1_ps(-0.0F), _mm256_castsi256_ps(_mm256_sllv_epi32(nibbles, left)));
    return _mm256_xor_ps(magnitude, signs);
}

// ((0 + 1) + (2 + 3)) and a fixed horizontal sum.
float horizontal(const __m256 (&acc)[4]) {
    const __m256 sum  = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
    const __m128 quad = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    const __m128 pair = _mm_add_ps(quad, _mm_movehl_ps(quad, quad));
    return _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps(pair, pair, 1)));
}

// Four accumulators of eight lanes over the blocks of 32 weights, the block's scale in the table.
template <int N>
void row_dots_n(const std::uint8_t* codes, const std::uint8_t* scales, std::int32_t k,
                const float* const* inputs, float* out) {
    const __m256 table  = magnitudes();
    const __m256i right = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i left  = _mm256_setr_epi32(28, 24, 20, 16, 12, 8, 4, 0);
    __m256 acc[N][4];
    for (int n = 0; n < N; ++n) {
        for (int s = 0; s < 4; ++s) { acc[n][s] = _mm256_setzero_ps(); }
    }
    for (std::int32_t g = 0; g < k / 32; ++g) {
        const __m256 scaled = _mm256_mul_ps(table, power(_mm256_set1_epi32(scales[g])));
        for (int s = 0; s < 4; ++s) {
            std::int32_t word = 0;
            std::memcpy(&word, codes + 16 * g + 4 * s, 4);
            const __m256 w = weights(scaled, _mm256_set1_epi32(word), right, left);
            for (int n = 0; n < N; ++n) {
                acc[n][s] =
                    _mm256_fmadd_ps(w, _mm256_loadu_ps(inputs[n] + 32 * g + 8 * s), acc[n][s]);
            }
        }
    }
    for (int n = 0; n < N; ++n) { out[n] = horizontal(acc[n]); }
}

void row_dots(const std::uint8_t* codes, const std::uint8_t* scales, std::int32_t k,
              const float* const* inputs, std::int32_t n, float* out) {
    for (; n >= 2; n -= 2, inputs += 2, out += 2) { row_dots_n<2>(codes, scales, k, inputs, out); }
    if (n == 1) { row_dots_n<1>(codes, scales, k, inputs, out); }
}

// The active neurons one by one. A dword of codes holds eight outputs; a register of accumulators
// takes the low or the high four of two dwords, the order of scale_word().
template <int N>
void group_outputs_n(const std::uint8_t* codes, const std::uint8_t* scales, std::uint32_t active,
                     const std::uint16_t (*h)[32], float* const* out) {
    const __m256 table      = magnitudes();
    const __m256i dwords[2] = {_mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1),
                               _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3)};
    const __m256i right[2]  = {_mm256_setr_epi32(0, 4, 8, 12, 0, 4, 8, 12),
                               _mm256_setr_epi32(16, 20, 24, 28, 16, 20, 24, 28)};
    const __m256i left[2]   = {_mm256_setr_epi32(28, 24, 20, 16, 28, 24, 20, 16),
                               _mm256_setr_epi32(12, 8, 4, 0, 12, 8, 4, 0)};
    for (std::int32_t b = 0; b < neuron_major::kOutputs; b += 32) {
        __m256 acc[N][4];
        for (int n = 0; n < N; ++n) {
            for (int s = 0; s < 4; ++s) { acc[n][s] = _mm256_setzero_ps(); }
        }
        for (std::uint32_t m = active; m != 0; m &= m - 1) {
            const int i         = std::countr_zero(m);
            const __m128i bytes = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(codes + i * neuron_major::kNeuronBytes + b / 2));
            __m256 w[4];
            for (int d = 0; d < 2; ++d) {
                const __m256i nibbles =
                    _mm256_permutevar8x32_epi32(_mm256_castsi128_si256(bytes), dwords[d]);
                for (int half = 0; half < 2; ++half) {
                    w[2 * half + d] = weights(table, nibbles, right[half], left[half]);
                }
            }
            for (int n = 0; n < N; ++n) {
                const __m256 value = _mm256_castsi256_ps(
                    _mm256_set1_epi32(static_cast<int>(std::uint32_t{h[n][i]} << 16)));
                for (int s = 0; s < 4; ++s) { acc[n][s] = _mm256_fmadd_ps(w[s], value, acc[n][s]); }
            }
        }
        for (int s = 0; s < 4; ++s) {
            const __m128i bytes =
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(scales + b + 8 * s));
            const __m256 factor = power(_mm256_cvtepu8_epi32(bytes));
            for (int n = 0; n < N; ++n) {
                float* o = out[n] + b + 8 * s;
                _mm256_storeu_ps(o, _mm256_fmadd_ps(acc[n][s], factor, _mm256_loadu_ps(o)));
            }
        }
    }
}

void group_outputs(const std::uint8_t* codes, const std::uint8_t* scales, std::uint32_t active,
                   const std::uint16_t (*h)[32], std::int32_t n, float* const* out) {
    for (; n >= 2; n -= 2, h += 2, out += 2) { group_outputs_n<2>(codes, scales, active, h, out); }
    if (n == 1) { group_outputs_n<1>(codes, scales, active, h, out); }
}

constexpr HostRelu2Executor::Kernels kKernels{
    .row_dots = nullptr, .row_dots_f32 = &row_dots, .group_outputs = &group_outputs};

} // namespace
} // namespace detail::avx2

const HostRelu2Executor::Kernels& host_relu2_avx2_kernels() { return detail::avx2::kKernels; }

} // namespace ninfer::ops::host
