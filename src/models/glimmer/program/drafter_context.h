#pragma once

#include <cstdint>
#include <optional>
#include <vector>

namespace ninfer::models::glimmer::detail {

// The drafter's context of every lane: which positions of its sequence the lane's rings and its
// pending features hold. The execution moves the device state; this says what may be used.
//
// A context is a contiguous run of fed positions [from, to). When a sequence ends its lane still
// holds its context, until another one starts there. A round reads the drafter's whole window
// before its frontier, so it needs a run that ends there and starts at the root or at least a
// window before: a sequence resumed without its context drafts again once a window has been fed.
class DrafterContext {
public:
    DrafterContext() = default;

    DrafterContext(std::uint32_t window, std::uint32_t lanes, std::uint32_t images)
        : window_(window), lanes_(lanes), images_(images) {}

    // Whether a round of the lane at `frontier` finds every position it reads.
    [[nodiscard]] bool covers(std::uint32_t lane, std::uint32_t frontier) const noexcept {
        if (lane >= lanes_.size()) { return false; }
        const std::optional<Run>& fed = lanes_[lane];
        return fed && fed->to == frontier && (fed->from == 0 || frontier - fed->from >= window_);
    }

    // The first position a lane must be fed for a round at `frontier` to find all it reads.
    [[nodiscard]] std::uint32_t reads_from(std::uint32_t frontier) const noexcept {
        return frontier > window_ ? frontier - window_ : 0U;
    }

    // The last position the lane was fed, plus one.
    [[nodiscard]] std::uint32_t end(std::uint32_t lane) const {
        const std::optional<Run>& fed = lanes_.at(lane);
        return fed ? fed->to : 0U;
    }

    // A sequence starts in the lane from the root. (One that goes on from the state the lane's last
    // one left there goes on with its context.)
    void reset(std::uint32_t lane) { lanes_.at(lane) = Run{}; }

    // An image of the lane is taken, or a sequence starts in the lane from an image; whether the
    // image holds a context.
    [[nodiscard]] bool save(std::uint32_t lane, std::uint32_t image) {
        images_.at(image) = lanes_.at(lane);
        return images_[image].has_value();
    }

    [[nodiscard]] bool restore(std::uint32_t lane, std::uint32_t image) {
        lanes_.at(lane) = images_.at(image);
        return lanes_[lane].has_value();
    }

    // The lane's sequence fed positions [position, position + count); then that only the first
    // `kept` of the last `count` stand.
    void feed(std::uint32_t lane, std::uint32_t position, std::uint32_t count) {
        std::optional<Run>& fed = lanes_.at(lane);
        if (!fed || fed->to != position) { fed = Run{.from = position}; }
        fed->to = position + count;
    }

    void cut(std::uint32_t lane, std::uint32_t count, std::uint32_t kept) {
        if (std::optional<Run>& fed = lanes_.at(lane)) { fed->to -= count - kept; }
    }

private:
    struct Run {
        std::uint32_t from = 0;
        std::uint32_t to   = 0;
    };

    std::uint32_t window_ = 0;
    std::vector<std::optional<Run>> lanes_, images_;
};

} // namespace ninfer::models::glimmer::detail
