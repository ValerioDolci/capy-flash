#pragma once

#include "models/frontend/published_output.h"
#include "ninfer/types.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models {

// The text of an output on its way out, per channel, with the end that may begin a stop string held
// back until more text decides. A value: copy it to preview text and keep or drop the copy.
class StopStringFilter {
public:
    // Publishes `text` on `channel`. With `match_stops`, on a stop string of `policy` the output
    // ends before it (after it with include_in_output) and true is returned.
    bool feed(const StopPolicy& policy, PublishedOutput& out, OutputChannel channel,
              std::string_view text, bool match_stops);
    // feed() of each delta, up to a match.
    bool feed(const StopPolicy& policy, PublishedOutput& out,
              const std::vector<OutputDelta>& deltas, bool match_stops);
    // Publishes the held text.
    void flush(PublishedOutput& out);
    // Forgets the held text.
    void drop() noexcept;

    // The matched stop string's index in the policy.
    [[nodiscard]] std::optional<std::uint32_t> matched() const noexcept { return matched_; }

private:
    std::array<std::string, 2> held_;
    std::optional<OutputChannel> held_channel_;
    std::optional<std::uint32_t> matched_;
};

} // namespace ninfer::models
