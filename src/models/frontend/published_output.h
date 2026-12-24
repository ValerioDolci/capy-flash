#pragma once

#include "models/frontend/turn_output.h"
#include "ninfer/types.h"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models {

// Deltas of one committed output transaction, in order, at most one per channel transition.
class PublishedOutput {
public:
    using iterator       = std::vector<OutputDelta>::iterator;
    using const_iterator = std::vector<OutputDelta>::const_iterator;

    [[nodiscard]] bool empty() const noexcept { return values_.empty(); }

    [[nodiscard]] std::size_t size() const noexcept { return values_.size(); }

    [[nodiscard]] iterator begin() noexcept { return values_.begin(); }

    [[nodiscard]] const_iterator begin() const noexcept { return values_.begin(); }

    [[nodiscard]] iterator end() noexcept { return values_.end(); }

    [[nodiscard]] const_iterator end() const noexcept { return values_.end(); }

    [[nodiscard]] OutputDelta& back() noexcept { return values_.back(); }

    [[nodiscard]] const OutputDelta& back() const noexcept { return values_.back(); }

    void clear() noexcept { values_.clear(); }

    // append_delta()
    void append(OutputChannel channel, std::string text) {
        append_delta(values_, channel, std::move(text));
    }

private:
    std::vector<OutputDelta> values_;
};

} // namespace ninfer::models
