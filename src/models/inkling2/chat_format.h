#pragma once

// How the Inkling 2 chat template serializes a conversation, as the Engine publishes it
// (LoadSummary::chat_format, LoadSummary::reasoning_efforts).

#include "ninfer/types.h"

#include <optional>
#include <string_view>

namespace ninfer::models::inkling2 {

inline constexpr std::string_view kChatFormat = "inkling2";

// The template maps every effort name to a level of its own (minimal 0.1, low 0.2, medium 0.7, high
// 0.9, xhigh and max 0.99) and takes a number in [0, 0.99], so names and numbers pass unchanged.
// It has no adaptive level: adaptive leaves the effort to its default (0.9) with thinking on.
inline constexpr ReasoningEffortMap kReasoningEfforts{.takes_number = true};

} // namespace ninfer::models::inkling2
