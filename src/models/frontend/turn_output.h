#pragma once

// What a family's reader of a generated turn publishes (output_session.h).

#include "ninfer/types.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models {

// Adds `text` to the last delta when the channel is unchanged; empty text is dropped.
inline void append_delta(std::vector<OutputDelta>& deltas, OutputChannel channel,
                         std::string text) {
    if (text.empty()) { return; }
    if (!deltas.empty() && deltas.back().channel == channel) {
        deltas.back().text += text;
    } else {
        deltas.push_back(OutputDelta{.channel = channel, .text = std::move(text)});
    }
}

// How the generated text ended. A tool call still open at ModelStop (the model's end-of-turn token
// inside the call) is completed when its arguments parse; one open at Cut (token budget, context
// limit, stop string, cancellation) stays ordinary content.
enum class ToolCallRegionEnd : std::uint8_t {
    ModelStop,
    Cut,
};

// What one token published.
struct OutputStep {
    std::vector<OutputDelta> deltas;
    // The token ends the turn.
    bool stop = false;
};

// The published deltas followed by `more`, delta by delta.
inline void extend_deltas(std::vector<OutputDelta>& deltas, std::vector<OutputDelta>&& more) {
    if (deltas.empty()) {
        deltas = std::move(more);
    } else {
        std::ranges::move(more, std::back_inserter(deltas));
    }
}

// What the end of the turn published, and what the turn held.
struct OutputTerminal {
    std::vector<OutputDelta> deltas;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics diagnostics;
};

} // namespace ninfer::models
