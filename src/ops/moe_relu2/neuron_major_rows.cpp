#include "ops/moe_relu2/neuron_major_rows.h"

#include "ops/moe_relu2/neuron_major.h"

#include <emmintrin.h>

#include <cstdint>

namespace ninfer::ops::neuron_major {
namespace {

constexpr int kRowBytes  = kNeurons / 2; // codes of one output
constexpr int kRowScales = kNeurons / kGroup;
constexpr int kLine      = 64;

static_assert(kCodeBytes == kNeurons * kNeuronBytes && kCodeBytes == kOutputs * kRowBytes);
static_assert(kScaleBytes == kRowScales * kGroupWords && kScaleBytes == kOutputs * kRowScales);

using Block = __m128i[16];

// The 16 x 16 bytes of r transposed: byte j of r[i] goes to byte i of r[j].
void transpose(Block& r) {
    Block t;
    const auto interleave = [](const Block& from, Block& to) {
        for (int i = 0; i < 8; ++i) {
            to[2 * i]     = _mm_unpacklo_epi8(from[i], from[i + 8]);
            to[2 * i + 1] = _mm_unpackhi_epi8(from[i], from[i + 8]);
        }
    };
    interleave(r, t);
    interleave(t, r);
    interleave(r, t);
    interleave(t, r);
}

__m128i load(const void* p) { return _mm_loadu_si128(static_cast<const __m128i*>(p)); }

} // namespace

// 128 outputs at a time: their codes are one cache line of every neuron, written past the caches
// (the bank is far larger than them and nothing reads it now). Pairs of rows first become one byte
// per neuron, read in the order of the rows; then the bytes of 32 pairs x 16 neurons are
// transposed.
void codes_from_rows(const std::byte* rows, std::byte* neurons) {
    constexpr int kOutputsAtOnce = 2 * kLine;
    constexpr int kPairs         = kOutputsAtOnce / 2;
    // Byte c of a pair: its two outputs of neuron 2c (even) or 2c + 1 (odd).
    alignas(kLine) std::uint8_t even[kPairs][kRowBytes], odd[kPairs][kRowBytes];
    const __m128i low  = _mm_set1_epi8(0x0F);
    const bool aligned = reinterpret_cast<std::uintptr_t>(neurons) % kLine == 0;
    for (int first = 0; first < kOutputs; first += kOutputsAtOnce) {
        for (int p = 0; p < kPairs; ++p) {
            const std::byte* const a =
                rows + static_cast<std::ptrdiff_t>(first + 2 * p) * kRowBytes;
            const std::byte* const b = a + kRowBytes;
            for (int c = 0; c < kRowBytes; c += 16) {
                const __m128i x = load(a + c);
                const __m128i y = load(b + c);
                _mm_store_si128(
                    reinterpret_cast<__m128i*>(even[p] + c),
                    _mm_or_si128(_mm_and_si128(x, low), _mm_slli_epi16(_mm_and_si128(y, low), 4)));
                _mm_store_si128(reinterpret_cast<__m128i*>(odd[p] + c),
                                _mm_or_si128(_mm_and_si128(_mm_srli_epi16(x, 4), low),
                                             _mm_andnot_si128(low, y)));
            }
        }
        for (int c = 0; c < kRowBytes; c += 16) { // neurons 2c .. 2c + 31
            alignas(kLine) std::uint8_t line[32][kLine];
            for (int q = 0; q < kLine; q += 16) {
                Block e, o;
                for (int p = 0; p < 16; ++p) {
                    e[p] = load(even[q + p] + c);
                    o[p] = load(odd[q + p] + c);
                }
                transpose(e);
                transpose(o);
                for (int j = 0; j < 16; ++j) {
                    _mm_store_si128(reinterpret_cast<__m128i*>(line[2 * j] + q), e[j]);
                    _mm_store_si128(reinterpret_cast<__m128i*>(line[2 * j + 1] + q), o[j]);
                }
            }
            for (int j = 0; j < 32; ++j) {
                std::byte* const to = neurons + (2 * c + j) * kNeuronBytes + first / 2;
                for (int q = 0; q < kLine; q += 16) {
                    const __m128i v = load(line[j] + q);
                    if (aligned) {
                        _mm_stream_si128(reinterpret_cast<__m128i*>(to + q), v);
                    } else {
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(to + q), v);
                    }
                }
            }
        }
    }
    _mm_sfence();
}

void scales_from_rows(const std::byte* rows, std::byte* groups) {
    int output[kOutputs]; // of each word of a group
    for (int r = 0; r < kOutputs; ++r) { output[scale_word(r)] = r; }
    for (int word = 0; word < kOutputs; word += 16) {
        for (int g = 0; g < kRowScales; g += 16) {
            Block x;
            for (int i = 0; i < 16; ++i) { x[i] = load(rows + output[word + i] * kRowScales + g); }
            transpose(x);
            for (int i = 0; i < 16; ++i) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(groups + (g + i) * kGroupWords + word),
                                 x[i]);
            }
        }
    }
}

} // namespace ninfer::ops::neuron_major
