#pragma once

#include "models/mistral5/execution/program_parameters.h"
#include "models/mistral5/execution/parameters.h"
#include "models/mistral5/program/program.h"

#include <cstdint>

namespace ninfer::models::mistral5 {

inline constexpr std::uint32_t kPrefillChunkAlignment = 128;
// The MTP's own drafts: --draft-tokens or --adaptive-draft (at most 5), and the window of the
// adaptive draft policy.
inline constexpr std::uint32_t kMaximumMtpDraftTokens = 7;
static_assert(kMaximumMtpDraftTokens <= kMaximumDraftPositions,
              "RuntimeStats counts acceptance at every draft position");

} // namespace ninfer::models::mistral5
