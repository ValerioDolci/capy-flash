#pragma once

// Structured output of a Program whose tokens are chosen on the Host, after the forward: the masks
// of its constrained rows (TokenMaskProvider), read where a row's token is chosen.

#include "runtime/contract/execution.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::runtime {

// The constraint of one row of a Program call.
class RowConstraint {
public:
    // The masks of the call over a vocabulary of `vocab` tokens: position 0 follows the committed
    // output, position i + 1 drafts[0..i].
    void fill(std::span<const TokenId> drafts, std::size_t vocab) {
        stride_ = (vocab + 31U) / 32U;
        words_.resize((drafts.size() + 1U) * stride_);
        dead_ = masks_->fill(row_, drafts, words_);
    }

    [[nodiscard]] std::span<const std::uint32_t> mask(std::size_t position) const {
        return std::span(words_).subspan(position * stride_, stride_);
    }

    // Whether the masks admit every one of `tokens`, chosen at positions 0, 1, ...
    [[nodiscard]] bool admit(std::span<const TokenId> tokens) const {
        for (std::size_t position = 0; position < tokens.size(); ++position) {
            const auto token = static_cast<std::uint32_t>(tokens[position]);
            if ((mask(position)[token / 32U] >> (token % 32U) & 1U) == 0U) { return false; }
        }
        return true;
    }

    // Whether the call's first `produced` tokens reached a position where no token is admitted.
    [[nodiscard]] bool dead_end(std::size_t produced) const noexcept {
        const std::uint32_t reached = produced >= 32U ? ~0U : (1U << produced) - 1U;
        return (dead_ & reached) != 0U;
    }

private:
    friend class RowConstraints;

    TokenMaskProvider* masks_ = nullptr;
    std::size_t row_          = 0;
    std::size_t stride_       = 0;
    std::vector<std::uint32_t> words_;
    std::uint32_t dead_ = 0;
};

// The tokens a row's constraint admits at a position of its call; empty: a free row, every token.
[[nodiscard]] inline std::span<const std::uint32_t> admitted(const RowConstraint* constraint,
                                                             std::size_t position) {
    return constraint != nullptr ? constraint->mask(position) : std::span<const std::uint32_t>{};
}

// The constraints of the rows of the current Program call; the mask memory outlives the call.
class RowConstraints {
public:
    // `masks` (null: no row is constrained) is borrowed until the next bind().
    void bind(TokenMaskProvider* masks, std::size_t rows) {
        for (std::size_t row = 0; row < rows_.size(); ++row) {
            RowConstraint& own = rows_[row];
            own.masks_ =
                masks != nullptr && row < rows && masks->constrained(row) ? masks : nullptr;
            own.row_  = row;
            own.dead_ = 0;
        }
    }

    // The constraint of batch row `row`, null for a free one.
    [[nodiscard]] RowConstraint* operator[](std::size_t row) {
        return rows_.at(row).masks_ != nullptr ? &rows_[row] : nullptr;
    }

private:
    std::array<RowConstraint, kMaximumEngineConcurrency> rows_;
};

} // namespace ninfer::runtime
