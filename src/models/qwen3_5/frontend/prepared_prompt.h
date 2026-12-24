#pragma once

#include "models/context/prompt.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::models::qwen3_5 {

using context::kPreparedSessionKeyCapacity;
using context::PreparedCacheOpportunity;
using context::PreparedContextCache;
using context::PreparedPrompt;
using context::PreparedPromptAccess;
using context::PreparedPromptData;
using context::PreparedSessionKey;
using context::PrepareStats;
using context::PromptIdentity;
using context::RewriteCheckpointKind;
using context::RewriteCheckpointSpec;

inline constexpr std::size_t kPreparedVisionPatchFeatures = 3ULL * 2ULL * 16ULL * 16ULL;
// The prompt ceiling (FrontendOptions::max_prompt_vision_tokens) and the one-item execution
// capacity are distinct: one prepared prompt retains several media items, which pass through the
// Vision tower one at a time.
inline constexpr std::uint64_t kMaximumVisionItemTokens = 16'384;

} // namespace ninfer::models::qwen3_5
