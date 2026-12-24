#pragma once

// How a Qwen chat template serializes a conversation, as the Engine publishes it
// (LoadSummary::chat_format, LoadSummary::reasoning_efforts). The artifact does not record the
// format: the frontend recognizes it from the template it renders with.

#include "ninfer/types.h"

#include <cstdint>
#include <string_view>

namespace ninfer::models::qwen3_5 {

enum class ChatFormat : std::uint8_t {
    // "<think>\n" + reasoning + "\n</think>\n\n" + content; tool results inside user turns
    // (Qwen3.5, Qwen3.6, Qwen3.8).
    Qwen3_5,
    // "<think>" + reasoning + "</think>" + content; tool results in their own "tool" turn.
    Qwen4,
};

[[nodiscard]] constexpr std::string_view chat_format_name(ChatFormat format) noexcept {
    return format == ChatFormat::Qwen4 ? "qwen4" : "qwen3.5";
}

// The Qwen3.8 template raises on every effort but xhigh, medium and low, and it lives in the
// artifact, so the wider OpenAI and Anthropic vocabularies fold onto those tiers here rather than
// in the template: high, max and adaptive render as xhigh; minimal renders as low. The Qwen3.6
// template ignores the effort.
inline constexpr ReasoningEffortMap kQwen3_5ReasoningEfforts{
    .none     = ReasoningEffort::None,
    .minimal  = ReasoningEffort::Low,
    .low      = ReasoningEffort::Low,
    .medium   = ReasoningEffort::Medium,
    .high     = ReasoningEffort::XHigh,
    .xhigh    = ReasoningEffort::XHigh,
    .max      = ReasoningEffort::XHigh,
    .adaptive = ReasoningEffort::XHigh,
};

// The Qwen4 template raises on every effort but xhigh, high, low and off (its default is high).
// The protocol names fold onto those tiers upward, as for Qwen3.8: minimal renders as low, medium
// and adaptive as high, max as xhigh; none and off disable thinking (the frontend renders off).
inline constexpr ReasoningEffortMap kQwen4ReasoningEfforts{
    .none     = ReasoningEffort::None,
    .minimal  = ReasoningEffort::Low,
    .low      = ReasoningEffort::Low,
    .medium   = ReasoningEffort::High,
    .high     = ReasoningEffort::High,
    .xhigh    = ReasoningEffort::XHigh,
    .max      = ReasoningEffort::XHigh,
    .adaptive = ReasoningEffort::High,
};

[[nodiscard]] constexpr const ReasoningEffortMap& reasoning_efforts(ChatFormat format) noexcept {
    return format == ChatFormat::Qwen4 ? kQwen4ReasoningEfforts : kQwen3_5ReasoningEfforts;
}

} // namespace ninfer::models::qwen3_5
