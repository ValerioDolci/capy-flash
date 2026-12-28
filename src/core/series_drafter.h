// Proposes the next tokens of a generated table, list or JSON array: text whose rows repeat one
// layout while some of its fields change by a rule. No weights, no GPU.
//
// The idea is Basalt's SuffixDrafter::propose_series (MIT License, Copyright (c) 2026 Jesús
// Gulfo): in three successive rows of equal length at least half the positions are identical; the
// others repeat over a cycle of up to four rows or are numbers that advance in equal steps. This
// one compares rows of fields instead of tokens: a run of digit tokens is one field, the number it
// spells, so a counter that gains a digit or a token (99, 100; 999, 1000) keeps the layout and is
// proposed too.
//
// The suffix drafter (core/suffix_drafter.h) proposes text that repeats exactly; this one the text
// that repeats but for its counters. Verification decides either way.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace ninfer::spec {

// The digit tokens of a vocabulary: every token spelled by one to three ASCII digits, and the
// token of every such spelling (-1: none). Numbers are spelled in groups of three digits from the
// right ("1400" = "1", "400"), as the tekken expression splits them.
class NumberTokens {
public:
    static constexpr int kGroup = 3;

    NumberTokens() = default;

    explicit NumberTokens(std::size_t vocabulary) : digits_(vocabulary, 0), value_(vocabulary, 0) {
        for (auto& ids : id_) { ids.fill(-1); }
    }

    // Token `id` decodes to `text`; any but one to three ASCII digits are ignored.
    void add(std::int32_t id, std::string_view text) {
        int value = 0;
        for (const char c : text) {
            if (c < '0' || c > '9') { return; }
            if (value < 1000) { value = value * 10 + (c - '0'); }
        }
        if (text.empty() || text.size() > std::size_t{kGroup}) { return; }
        add(id, static_cast<int>(text.size()), value);
    }

    // Token `id` is spelled by `digits` (1..3) digits of value `value`.
    void add(std::int32_t id, int digits, int value) {
        digits_[static_cast<std::size_t>(id)] = std::uint8_t(digits);
        value_[static_cast<std::size_t>(id)]  = std::uint16_t(value);
        id_[static_cast<std::size_t>(digits - 1)][static_cast<std::size_t>(value)] = id;
    }

    [[nodiscard]] bool empty() const noexcept { return digits_.empty(); }

    // The digits a token spells, 0 for any other token.
    [[nodiscard]] int digits(std::int32_t id) const noexcept {
        return id >= 0 && static_cast<std::size_t>(id) < digits_.size()
                   ? digits_[static_cast<std::size_t>(id)]
                   : 0;
    }

    [[nodiscard]] int value(std::int32_t id) const noexcept {
        return value_[static_cast<std::size_t>(id)];
    }

    [[nodiscard]] std::int32_t token(int digits, int value) const noexcept {
        return id_[static_cast<std::size_t>(digits - 1)][static_cast<std::size_t>(value)];
    }

private:
    std::vector<std::uint8_t> digits_;
    std::vector<std::uint16_t> value_;
    std::array<std::array<std::int32_t, 1000>, kGroup> id_{};
};

class SeriesDrafter {
public:
    static constexpr int kMaxStride = 256; // fields of a row
    static constexpr int kMaxCycle  = 4;   // rows after which a field repeats
    static constexpr int kMinTokens = 8;   // a shorter proposal is none

    explicit SeriesDrafter(const NumberTokens& numbers) : numbers_(&numbers) {}

    void reset();
    // Adds tokens of the text (the end of the prompt, then every accepted token).
    void append(const std::int32_t* tokens, std::size_t n);

    // Up to `max_k` next tokens; 0 without a layout three rows deep, or for fewer than kMinTokens.
    [[nodiscard]] int propose(int max_k, std::int32_t* out) const;

private:
    // A token that is no digit run (digits 0), or a number of `digits` digits, leading zeros
    // counted.
    struct Field {
        std::int64_t value = 0; // the number, or the token id
        int digits         = 0;

        bool operator==(const Field&) const = default;
    };

    static constexpr int kMaxDigits = 15;
    static constexpr std::size_t kKeep =
        static_cast<std::size_t>(kMaxStride) * 2 * static_cast<std::size_t>(kMaxCycle);

    // The field `row` (0 = next) rows on in the column that ends at `last`, rows `stride` apart,
    // `depth` rows deep.
    [[nodiscard]] static bool next(const Field* last, int stride, int depth, int row, Field& out);
    [[nodiscard]] bool spell(const Field& field, std::vector<std::int32_t>& out) const;
    void close_number();

    const NumberTokens* numbers_;
    std::vector<Field> fields_;      // complete fields; at least the last kKeep of them
    std::vector<std::int32_t> tail_; // the digit tokens after them: a number that may go on
    mutable std::vector<std::int32_t> text_;
};

} // namespace ninfer::spec
