#pragma once

// The shared dice of a model's sampler and its drafter: Gumbel noise as a pure function of (seed,
// position, token), on the Host and on the device.
//
//   g(seed, position, token) = -log(-log u),  u uniform in (0, 1) from a counter-based hash
//
// argmax_v (logit_v / T + g_v) over a set of tokens is one draw from softmax(logit / T) over that
// set. The noise of a token does not depend on which other tokens take part, so a drafter that adds
// the same noise to its own scores at the position it drafts lands on the model's draw far more
// often than its most likely token does, and the model's draws stay those of the same seed without
// a drafter. `position` is the position of the last token before the drawn one (the column whose
// logits are read), on both sides.
//
// The random bits are the same everywhere. The two logarithms are FP32 library calls, whose last
// bits differ between the Host and CUDA: within kGumbelTolerance * max(1, |g|). Only one side may
// therefore decide the text (the model's sampler); on the other a difference can at most turn a
// draw whose two best scores are that close, which costs a draft.

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#    define NINFER_GUMBEL_HD __host__ __device__
#else
#    define NINFER_GUMBEL_HD
#endif

namespace ninfer {

inline constexpr float kGumbelTolerance = 0x1p-21F;

// SplitMix64's step: a bijection of the 64-bit words.
NINFER_GUMBEL_HD inline std::uint64_t gumbel_mix(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
}

NINFER_GUMBEL_HD inline float gumbel_noise(std::uint64_t seed, std::uint32_t position,
                                           std::uint32_t token) noexcept {
    const std::uint64_t key  = gumbel_mix(seed ^ (position * 0xd1b54a32d192ed03ULL));
    const std::uint64_t bits = gumbel_mix(key ^ (token * 0x2545f4914f6cdd1dULL));
    // Bit 0 chooses the half of (0, 1) and the others the distance from that half's end, in
    // [2^-64, 1/2]: both tails of the noise keep FP32's relative precision.
    const float distance = static_cast<float>(static_cast<std::int64_t>(bits >> 1U) | 1) * 0x1p-64F;
    const float exponential = (bits & 1U) != 0 ? -logf(distance) : -log1pf(-distance);
    return -logf(exponential);
}

} // namespace ninfer
