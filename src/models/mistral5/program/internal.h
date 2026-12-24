#pragma once

#include "models/mistral5/execution/program_parameters.h"
#include "models/mistral5/execution/parameters.h"
#include "models/mistral5/program/program.h"

#include <cstdint>

namespace ninfer::models::mistral5 {

inline constexpr std::uint32_t kPrefillChunkAlignment = 128;
// The widest verified MTP window minus its anchor: --draft-tokens (at most 5) or a prompt-lookup
// window (the host experts and expert slots take at most 8 tokens per call).
inline constexpr std::uint32_t kMaximumMtpDraftTokens = 7;
static_assert(kMaximumMtpDraftTokens <= kMaximumDraftPositions,
              "RuntimeStats counts acceptance at every draft position");

} // namespace ninfer::models::mistral5
