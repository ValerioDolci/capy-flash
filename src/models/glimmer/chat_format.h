#pragma once

// How the Glimmer chat template serializes a conversation, as the Engine publishes it
// (LoadSummary::chat_format, LoadSummary::reasoning_efforts).

#include "ninfer/types.h"

#include <optional>
#include <string_view>

namespace ninfer::models::glimmer {

// Messages "<|start|>assistant to=RECIPIENT<|message|>" + body + "<|eom|>" or "<|eot|>": reasoning
// to=self, tool calls "<atem:invoke>" to the tool, the answer to=user.
inline constexpr std::string_view kChatFormat = "glimmer";

// The template raises on every effort but low, medium, high and xhigh (its default is xhigh): none,
// off and minimal fold to low (it has no thinking switch), max to xhigh; adaptive leaves the effort
// to its default.
inline constexpr ReasoningEffortMap kReasoningEfforts{
    .none     = ReasoningEffort::Low,
    .minimal  = ReasoningEffort::Low,
    .low      = ReasoningEffort::Low,
    .medium   = ReasoningEffort::Medium,
    .high     = ReasoningEffort::High,
    .xhigh    = ReasoningEffort::XHigh,
    .max      = ReasoningEffort::XHigh,
    .adaptive = std::nullopt,
};

} // namespace ninfer::models::glimmer
