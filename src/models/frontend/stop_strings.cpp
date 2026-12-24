#include "models/frontend/stop_strings.h"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace ninfer::models {
namespace {

std::size_t channel_index(OutputChannel channel) noexcept {
    return channel == OutputChannel::Reasoning ? 0 : 1;
}

// Longest proper prefix of `marker` that ends `text`.
std::size_t longest_suffix_prefix(std::string_view text, std::string_view marker) {
    const std::size_t maximum = std::min(text.size(), marker.size() - 1);
    for (std::size_t size = maximum; size != 0; --size) {
        if (text.substr(text.size() - size) == marker.substr(0, size)) { return size; }
    }
    return 0;
}

} // namespace

bool StopStringFilter::feed(const StopPolicy& policy, PublishedOutput& out, OutputChannel channel,
                            std::string_view text, bool match_stops) {
    if (text.empty()) { return false; }
    if (held_channel_ && *held_channel_ != channel) { flush(out); }
    std::string& held    = held_[channel_index(channel)];
    std::string combined = std::move(held);
    held.clear();
    combined.append(text);
    if (match_stops) {
        std::size_t best    = std::string::npos;
        std::uint32_t order = 0;
        for (std::size_t index = 0; index < policy.strings.size(); ++index) {
            const StopString& stop = policy.strings[index];
            if (stop.channel != channel) { continue; }
            const std::size_t found = combined.find(stop.text);
            if (found != std::string::npos && (best == std::string::npos || found < best)) {
                best  = found;
                order = static_cast<std::uint32_t>(index);
            }
        }
        if (best != std::string::npos) {
            out.append(channel, combined.substr(0, best));
            if (policy.strings[order].include_in_output) {
                out.append(channel, policy.strings[order].text);
            }
            matched_ = order;
            held_channel_.reset();
            return true;
        }
    }
    std::size_t hold = 0;
    for (const StopString& stop : policy.strings) {
        if (stop.channel == channel) {
            hold = std::max(hold, longest_suffix_prefix(combined, stop.text));
        }
    }
    out.append(channel, combined.substr(0, combined.size() - hold));
    held          = combined.substr(combined.size() - hold);
    held_channel_ = hold != 0 ? std::optional<OutputChannel>(channel) : std::nullopt;
    return false;
}

bool StopStringFilter::feed(const StopPolicy& policy, PublishedOutput& out,
                            const std::vector<OutputDelta>& deltas, bool match_stops) {
    for (const OutputDelta& delta : deltas) {
        if (feed(policy, out, delta.channel, delta.text, match_stops)) { return true; }
    }
    return false;
}

void StopStringFilter::flush(PublishedOutput& out) {
    if (!held_channel_) { return; }
    std::string& held = held_[channel_index(*held_channel_)];
    out.append(*held_channel_, std::move(held));
    held.clear();
    held_channel_.reset();
}

void StopStringFilter::drop() noexcept {
    for (std::string& held : held_) { held.clear(); }
    held_channel_.reset();
}

} // namespace ninfer::models
