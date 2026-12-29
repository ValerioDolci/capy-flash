#pragma once

// The neuron-major layout of an expert's down weights W2 [H = 768 outputs, I = 4096 neurons] in
// host memory. It holds the codes and scale words of the bank's row-major layout
// (ops/moe_relu2/mxfp4.h: row r at r * I/2 and r * I/32) in the same bytes per plane, with the
// weights of one neuron together: the CPU executor reads those of the active neurons only.
//   codes : neuron n at n * H/2; output r in byte r/2, the low nibble for even r
//   scales: neurons 32g .. 32g + 31 share the H words at g * H; output r's is word scale_word(r)
// Within a block of 32 outputs the scale words follow the order in which the AVX-512 unpacks leave
// the outputs: outputs 0-3, 8-11, 16-19, 24-27, then 4-7, 12-15, 20-23, 28-31.
// The device keeps the row-major layout: a copy to it restores the rows.

#include <cstdint>

#if defined(__CUDACC__)
#    define NINFER_NEURON_MAJOR_HD __host__ __device__
#else
#    define NINFER_NEURON_MAJOR_HD
#endif

namespace ninfer::ops::neuron_major {

inline constexpr std::int32_t kOutputs = 768;
inline constexpr std::int32_t kNeurons = 4096;
inline constexpr std::int32_t kGroup   = 32; // neurons of one scale word, outputs of one block

inline constexpr std::int64_t kNeuronBytes = kOutputs / 2; // codes of one neuron
inline constexpr std::int64_t kGroupWords  = kOutputs;     // scale words of one neuron group

// Position of output r's scale word within its group's kGroupWords.
NINFER_NEURON_MAJOR_HD constexpr std::int32_t scale_word(std::int32_t r) {
    const std::int32_t block = r / kGroup * kGroup, in_block = r % kGroup;
    const std::int32_t lane = in_block / 8, i = in_block % 8;
    return block + (i < 4 ? 4 * lane + i : 16 + 4 * lane + (i - 4));
}

} // namespace ninfer::ops::neuron_major

#undef NINFER_NEURON_MAJOR_HD
