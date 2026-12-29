#pragma once

// Writes the W2 planes of one expert in the neuron-major layout (neuron_major.h) from the rows the
// artifact stores: the loader applies it to a bank as it reads it.

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::neuron_major {

inline constexpr std::int64_t kCodeBytes  = 1'572'864; // one expert's codes
inline constexpr std::int64_t kScaleBytes = 98'304;    // one expert's scale words

// `rows`: 768 rows of 2048 code bytes; `neurons`: 4096 neurons of kNeuronBytes. No overlap.
void codes_from_rows(const std::byte* rows, std::byte* neurons);
// `rows`: 768 rows of 128 scale words; `groups`: 128 neuron groups of kGroupWords. No overlap.
void scales_from_rows(const std::byte* rows, std::byte* groups);

} // namespace ninfer::ops::neuron_major
