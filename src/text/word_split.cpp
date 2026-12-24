#include "text/word_split.h"

#include "text/unicode.h"

#include <utf8proc/utf8proc.h>

namespace ninfer::text {
namespace {

// Character classes of the expressions, one bit each.
enum CharClass : std::uint8_t {
    kLetter  = 1U << 0U, // \p{L}
    kNumber  = 1U << 1U, // \p{N}
    kUpper   = 1U << 2U, // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
    kLower   = 1U << 3U, // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
    kSpace   = 1U << 4U, // \s: the Unicode White_Space property
    kNewline = 1U << 5U, // [\r\n]
};

bool is_white_space(std::int32_t cp) noexcept {
    return (cp >= 0x09 && cp <= 0x0d) || cp == 0x20 || cp == 0x85 || cp == 0xa0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200a) || cp == 0x2028 || cp == 0x2029 || cp == 0x202f ||
           cp == 0x205f || cp == 0x3000;
}

std::uint8_t char_class(std::int32_t cp) noexcept {
    std::uint8_t bits = 0;
    switch (utf8proc_category(cp)) {
    case UTF8PROC_CATEGORY_LU:
    case UTF8PROC_CATEGORY_LT:
        bits = kLetter | kUpper;
        break;
    case UTF8PROC_CATEGORY_LL:
        bits = kLetter | kLower;
        break;
    case UTF8PROC_CATEGORY_LM:
    case UTF8PROC_CATEGORY_LO:
        bits = kLetter | kUpper | kLower;
        break;
    case UTF8PROC_CATEGORY_MN:
    case UTF8PROC_CATEGORY_MC:
    case UTF8PROC_CATEGORY_ME:
        bits = kUpper | kLower;
        break;
    case UTF8PROC_CATEGORY_ND:
    case UTF8PROC_CATEGORY_NL:
    case UTF8PROC_CATEGORY_NO:
        bits = kNumber;
        break;
    default:
        break;
    }
    if (is_white_space(cp)) { bits |= kSpace; }
    if (cp == '\r' || cp == '\n') { bits |= kNewline; }
    return bits;
}

} // namespace

WordSplitter::WordSplitter(std::string_view text, const WordRules& rules)
    : text_(text), rules_(rules) {
    for (std::size_t offset = 0; offset < text.size();) {
        const unicode_internal::CodepointSpan cp =
            unicode_internal::utf8_codepoint_at(text, offset, "Tokenizer::encode input");
        offsets_.push_back(offset);
        classes_.push_back(char_class(cp.value));
        values_.push_back(cp.value);
        offset += cp.length;
    }
    offsets_.push_back(text.size());
}

std::string_view WordSplitter::next() {
    if (next_ >= size()) { return {}; }
    const std::size_t begin = next_;
    next_                   = word_end(begin);
    return text_.substr(offsets_[begin], offsets_[next_] - offsets_[begin]);
}

// [^\r\n\p{L}\p{N}]
bool WordSplitter::prefix_class(std::size_t i) const noexcept {
    return i < size() && !has(i, kNewline | kLetter | kNumber);
}

// [^\s\p{L}\p{N}]
bool WordSplitter::punctuation_class(std::size_t i) const noexcept {
    return i < size() && !has(i, kSpace | kLetter | kNumber);
}

// The end of a word whose letters end at `i`: with contractions, after the one that follows.
std::size_t WordSplitter::letters_end(std::size_t i) const noexcept {
    if (!rules_.contractions || i >= size() || values_[i] != '\'') { return i; }
    const auto lower = [&](std::size_t k) -> std::int32_t {
        if (k >= size()) { return 0; }
        const std::int32_t cp = values_[k];
        return cp >= 'A' && cp <= 'Z' ? cp - 'A' + 'a' : cp;
    };
    constexpr std::string_view suffixes[] = {"s", "t", "re", "ve", "m", "ll", "d"};
    for (std::string_view suffix : suffixes) {
        bool match = true;
        for (std::size_t k = 0; k < suffix.size() && match; ++k) {
            match = lower(i + 1 + k) == suffix[k];
        }
        if (match) { return i + 1 + suffix.size(); }
    }
    return i;
}

// Codepoint index after the match starting at codepoint `begin`. The alternatives are tried in
// order, each with the backtracking of the leftmost-first regex engine resolved in closed form.
std::size_t WordSplitter::word_end(std::size_t begin) const noexcept {
    const std::size_t prefixed = begin + 1;
    // P? [Lu Lt Lm Lo M]* [Ll Lm Lo M]+ contraction?
    for (const bool use_prefix : {true, false}) {
        if (use_prefix && !prefix_class(begin)) { continue; }
        const std::size_t start = use_prefix ? prefixed : begin;
        const std::size_t upper = run(start, kUpper);
        if (has(upper, kLower)) { return letters_end(run(upper, kLower)); }
        for (std::size_t k = upper; k > start; --k) {
            if (has(k - 1, kLower)) { return letters_end(k); }
        }
    }
    // P? [Lu Lt Lm Lo M]+ [Ll Lm Lo M]* contraction?
    for (const bool use_prefix : {true, false}) {
        if (use_prefix && !prefix_class(begin)) { continue; }
        const std::size_t start = use_prefix ? prefixed : begin;
        const std::size_t upper = run(start, kUpper);
        if (upper > start) { return letters_end(run(upper, kLower)); }
    }
    // Digits: \p{N}{1,3}, or \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})), after which \p{N}{1,2} is never
    // reached.
    if (has(begin, kNumber)) {
        if (rules_.digits_from_the_end) {
            const std::size_t digits = run(begin, kNumber) - begin;
            return begin + (digits - 1) % 3 + 1;
        }
        std::size_t end = begin;
        while (end < begin + 3 && has(end, kNumber)) { ++end; }
        return end;
    }
    // ' '? [^\s\p{L}\p{N}]+ [\r\n/]*
    {
        std::size_t start = begin;
        if (values_[begin] == ' ' && punctuation_class(prefixed)) { start = prefixed; }
        if (punctuation_class(start)) {
            std::size_t end = start;
            while (punctuation_class(end)) { ++end; }
            while (end < size() && (has(end, kNewline) || values_[end] == '/')) { ++end; }
            return end;
        }
    }
    // \s*[\r\n]+   \s+(?!\S)   \s+
    if (has(begin, kSpace)) {
        const std::size_t end = run(begin, kSpace);
        for (std::size_t k = end; k > begin; --k) {
            if (has(k - 1, kNewline)) { return k; }
        }
        if (end == size() || end - begin == 1) { return end; }
        return end - 1;
    }
    // Every codepoint matches one alternative; kept for a character outside all classes.
    return prefixed;
}

} // namespace ninfer::text
