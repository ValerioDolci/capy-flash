#pragma once

#include "runtime/contract/request.h"

#include <cstdint>
#include <cstdlib>

namespace ninfer::runtime {

class GenerationBudget {
public:
    GenerationBudget(std::uint32_t effective_tokens, FinishReason limit_reason)
        : remaining_(effective_tokens), limit_reason_(limit_reason) {
        if (limit_reason_ != FinishReason::OutputLimit &&
            limit_reason_ != FinishReason::ContextCapacity) {
            std::abort();
        }
    }

    [[nodiscard]] std::uint32_t remaining() const noexcept { return remaining_; }

    [[nodiscard]] FinishReason limit_reason() const noexcept { return limit_reason_; }

    void commit(std::uint32_t tokens) noexcept {
        if (tokens > remaining_) { std::abort(); }
        remaining_ -= tokens;
    }

    // Narrows the licensed output to a bounded completion; when the bound is tighter than what
    // remains, the budget reports `reason` when it runs out. Returns whether it was tighter.
    bool cap_remaining(std::uint32_t limit, FinishReason reason) noexcept {
        if (limit >= remaining_) { return false; }
        remaining_    = limit;
        limit_reason_ = reason;
        return true;
    }

private:
    std::uint32_t remaining_   = 0;
    FinishReason limit_reason_ = FinishReason::None;
};

} // namespace ninfer::runtime
