#pragma once

// The pre-tokenization of the byte-level BPE tokenizers that descend from o200k: the text splits
// into words, each encoded on its own. WordRules names what a tokenizer file declares and what its
// expression means; the expression itself is written out in word_split.cpp.

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace ninfer::text {

struct WordRules {
    // The expression in the tokenizer file. A tokenizer loads only with its exact text.
    std::string_view pattern;
    // A letter run takes the English contraction after it: (?i:'s|'t|'re|'ve|'m|'ll|'d)?
    bool contractions = false;
    // A digit run splits in threes from its end, the first group taking the remainder; otherwise
    // from its start.
    bool digits_from_the_end = false;
};

inline constexpr WordRules kO200kWords{
    .pattern =
        R"o200k([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)o200k",
    .contractions = true,
};

inline constexpr WordRules kTekkenWords{
    .pattern =
        R"tekken([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)tekken",
    .digits_from_the_end = true,
};

// The words of a text, in order; together they are the whole text.
class WordSplitter {
public:
    // std::invalid_argument when `text`, which must outlive the splitter, is not valid UTF-8.
    WordSplitter(std::string_view text, const WordRules& rules);

    // The next word, empty after the last one.
    [[nodiscard]] std::string_view next();

private:
    [[nodiscard]] std::size_t size() const noexcept { return classes_.size(); }

    // Whether codepoint `i` is in one of the classes `bits`; none past the end.
    [[nodiscard]] bool has(std::size_t i, std::uint8_t bits) const noexcept {
        return i < classes_.size() && (classes_[i] & bits) != 0;
    }

    // The first codepoint from `i` on outside the classes `bits`.
    [[nodiscard]] std::size_t run(std::size_t i, std::uint8_t bits) const noexcept {
        while (has(i, bits)) { ++i; }
        return i;
    }

    [[nodiscard]] bool prefix_class(std::size_t i) const noexcept;
    [[nodiscard]] bool punctuation_class(std::size_t i) const noexcept;
    [[nodiscard]] std::size_t letters_end(std::size_t i) const noexcept;
    [[nodiscard]] std::size_t word_end(std::size_t begin) const noexcept;

    std::string_view text_;
    WordRules rules_;
    std::vector<std::size_t> offsets_; // byte offset of each codepoint, plus text_.size()
    std::vector<std::uint8_t> classes_;
    std::vector<std::int32_t> values_;
    std::size_t next_ = 0; // codepoint index of the next word
};

} // namespace ninfer::text
