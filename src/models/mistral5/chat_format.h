#pragma once

// How the Mistral 5 chat template serializes a conversation, as the Engine publishes it
// (LoadSummary::chat_format, LoadSummary::reasoning_efforts).

#include "ninfer/types.h"

#include <optional>
#include <string_view>

namespace ninfer::models::mistral5 {

// "[THINK]" + reasoning + "[/THINK]" + content; tool calls "[TOOL_CALLS]name[ARGS]{json}".
inline constexpr std::string_view kChatFormat = "mistral5";

// The template (v15) takes low, high and max: none, minimal and off fold to low, medium to high,
// xhigh to max; adaptive leaves the effort to its default.
inline constexpr ReasoningEffortMap kReasoningEfforts{
    .none     = ReasoningEffort::Low,
    .minimal  = ReasoningEffort::Low,
    .low      = ReasoningEffort::Low,
    .medium   = ReasoningEffort::High,
    .high     = ReasoningEffort::High,
    .xhigh    = ReasoningEffort::Max,
    .max      = ReasoningEffort::Max,
    .adaptive = std::nullopt,
};

} // namespace ninfer::models::mistral5
