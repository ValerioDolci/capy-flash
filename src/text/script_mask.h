#pragma once

// Script mask (EngineOptions::masked_scripts, serve --mask-scripts): the tokens of a byte-level
// vocabulary the sampler may draw when no character of some scripts may be written.
//
// A token is masked when it can write part of a masked character:
//  - a complete character of the token, decoded from its first byte that is not a UTF-8
//    continuation byte, is masked; or
//  - the token ends inside a character (a lead byte followed by fewer continuation bytes than the
//    lead announces) and a masked character starts with those bytes.
// The continuation bytes a token starts with complete a character that earlier tokens began, and
// the token that holds its lead byte already passed the second test for every completion. Hence
// no sequence of allowed tokens writes a masked character under the output's UTF-8 decoding
// (strict, a malformed sequence becomes U+FFFD and its next byte is decoded again), however the
// tokens split the characters. Tokens that write no text (special tokens, invalid IDs) stay
// allowed.
//
// The groups leave U+1000-U+2FFF to no script: every byte-level vocabulary has the one-byte tokens
// E1 and E2, which the tokenizer uses to write Greek Extended, phonetic letters (subscripts,
// superscripts), Latin Extended Additional, punctuation, arrows and mathematical symbols; masking
// one character of those ranges would mask them. Myanmar, Georgian, Hangul Jamo, Ethiopic,
// Cherokee, Canadian syllabics, Khmer, Mongolian, Glagolitic, Coptic, Tifinagh and the CJK and
// Kangxi radicals therefore stay writable.

#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::text {

struct CodePointRange {
    char32_t first = 0;
    char32_t last  = 0; // inclusive
};

// The code points of one group, ascending and disjoint.
[[nodiscard]] std::span<const CodePointRange> masked_script_ranges(MaskedScript script) noexcept;
[[nodiscard]] std::string_view masked_script_name(MaskedScript script) noexcept;

// "none" (no group), "non-latin" (every group) or comma-separated group names, each at most
// once. Throws std::invalid_argument naming the accepted values.
[[nodiscard]] std::vector<MaskedScript> parse_masked_scripts(std::string_view list);
// "none" or the comma-separated names of `scripts`.
[[nodiscard]] std::string format_masked_scripts(std::span<const MaskedScript> scripts);

// `token_text(v)`: the bytes token v writes, or nullopt when it writes no text. Returns
// ceil(token_domain / 32) words: bit v % 32 of word v / 32 set = token v allowed; the bits at or
// above token_domain are clear.
[[nodiscard]] std::vector<std::uint32_t>
script_token_mask(std::size_t token_domain, std::span<const MaskedScript> scripts,
                  const std::function<std::optional<std::string_view>(std::size_t)>& token_text);

} // namespace ninfer::text
