#include "core/series_drafter.h"

#include <algorithm>

namespace ninfer::spec {
namespace {

int digit_count(std::int64_t value) {
    int n = 1;
    while (value >= 10) {
        value /= 10;
        ++n;
    }
    return n;
}

} // namespace

void SeriesDrafter::reset() {
    fields_.clear();
    tail_.clear();
}

void SeriesDrafter::close_number() {
    if (tail_.empty()) { return; }
    Field number;
    for (const std::int32_t id : tail_) {
        const int digits = numbers_->digits(id);
        if (number.digits + digits > kMaxDigits) {
            // Too long for a counter: its tokens are fields of their own.
            for (const std::int32_t token : tail_) { fields_.push_back({token, 0}); }
            tail_.clear();
            return;
        }
        for (int i = 0; i < digits; ++i) { number.value *= 10; }
        number.value += numbers_->value(id);
        number.digits += digits;
    }
    fields_.push_back(number);
    tail_.clear();
}

void SeriesDrafter::append(const std::int32_t* tokens, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        if (numbers_->digits(tokens[i]) > 0) {
            tail_.push_back(tokens[i]);
            continue;
        }
        close_number();
        fields_.push_back({tokens[i], 0});
        if (fields_.size() >= 4 * kKeep) {
            fields_.erase(fields_.begin(), fields_.end() - static_cast<std::ptrdiff_t>(kKeep));
        }
    }
}

bool SeriesDrafter::next(const Field* last, int stride, int depth, int row, Field& out) {
    // A cycle of `c` rows needs two whole turns, a constant three rows.
    for (int c = 1; c <= kMaxCycle; ++c) {
        const int rows = std::max(3, 2 * c);
        if (rows > depth) { break; }
        int j = c;
        while (j < rows && last[-j * stride] == last[(c - j) * stride]) { ++j; }
        if (j == rows) {
            out = last[(row % c + 1 - c) * stride];
            return true;
        }
    }
    const Field& a = last[0];
    const Field& b = last[-stride];
    const Field& c = last[-2 * stride];
    if (a.digits == 0 || b.digits == 0 || c.digits == 0) { return false; }
    const std::int64_t step = a.value - b.value;
    if (step != b.value - c.value) { return false; }
    out.value = a.value + step * (row + 1);
    if (out.value < 0) { return false; }
    // Zero padding ("007") keeps its width.
    const bool padded = a.digits > digit_count(a.value) || b.digits > digit_count(b.value) ||
                        c.digits > digit_count(c.value);
    out.digits = digit_count(out.value);
    if (padded) { out.digits = std::max(out.digits, a.digits); }
    return out.digits <= kMaxDigits;
}

bool SeriesDrafter::spell(const Field& field, std::vector<std::int32_t>& out) const {
    if (field.digits == 0) {
        out.push_back(static_cast<std::int32_t>(field.value));
        return true;
    }
    std::int64_t unit = 1; // of the group's last digit
    int left          = field.digits;
    for (int d = left; d > NumberTokens::kGroup; d -= NumberTokens::kGroup) { unit *= 1000; }
    while (left > 0) {
        const int digits      = (left - 1) % NumberTokens::kGroup + 1;
        const auto value      = static_cast<int>(field.value / unit % 1000);
        const std::int32_t id = numbers_->token(digits, value);
        if (id < 0) { return false; }
        out.push_back(id);
        left -= digits;
        unit /= 1000;
    }
    return true;
}

int SeriesDrafter::propose(int max_k, std::int32_t* out) const {
    const int n = static_cast<int>(std::min(fields_.size(), kKeep));
    // A number too long for a counter has no next row, and every layout would spell it again.
    if (max_k < kMinTokens || n < 6 || tail_.size() > static_cast<std::size_t>(kMaxDigits)) {
        return 0;
    }
    const Field* const end = fields_.data() + fields_.size();
    const std::size_t want = static_cast<std::size_t>(max_k) + tail_.size();
    for (int stride = 2; stride <= std::min(n / 3, kMaxStride); ++stride) {
        // The latest fields follow the layout, or the rows have shifted. Two in a row may be new:
        // a counter beside another.
        if (end[-1] != end[-1 - stride] && end[-2] != end[-2 - stride]) { continue; }
        int changes = 0;
        for (int i = 1; i <= stride && changes <= stride / 2; ++i) {
            changes += end[-i] == end[-i - stride] && end[-i] == end[-i - 2 * stride] ? 0 : 1;
        }
        if (changes > stride / 2) { continue; }
        text_.clear();
        bool known = true;
        for (int i = 0; known && text_.size() < want; ++i) {
            Field field;
            known = next(end - stride + i % stride, stride, n / stride, i / stride, field) &&
                    spell(field, text_);
        }
        // The number the text stands in goes on as the row's does, or this is not the row.
        const std::size_t tokens = std::min(text_.size(), want);
        if (tokens < tail_.size() + static_cast<std::size_t>(kMinTokens) ||
            !std::equal(tail_.begin(), tail_.end(), text_.begin())) {
            continue;
        }
        const auto k = static_cast<int>(tokens - tail_.size());
        std::copy_n(text_.begin() + static_cast<std::ptrdiff_t>(tail_.size()), k, out);
        return k;
    }
    return 0;
}

} // namespace ninfer::spec
