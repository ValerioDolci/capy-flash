#include "text/script_mask.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

namespace ninfer::text {
namespace {

// Unicode blocks of each group.
constexpr std::array kCjk{
    // CJK Symbols and Punctuation, Hiragana, Katakana, Bopomofo, Hangul Compatibility Jamo,
    // Kanbun, Bopomofo Extended, CJK Strokes, Katakana Phonetic Extensions, Enclosed CJK Letters
    // and Months, CJK Compatibility, CJK Unified Ideographs Extension A, Yijing Hexagram Symbols,
    // CJK Unified Ideographs, Yi Syllables, Yi Radicals.
    CodePointRange{0x3000, 0xA4CF},
    CodePointRange{0xA960, 0xA97F},   // Hangul Jamo Extended-A
    CodePointRange{0xAC00, 0xD7FF},   // Hangul Syllables, Hangul Jamo Extended-B
    CodePointRange{0xF900, 0xFAFF},   // CJK Compatibility Ideographs
    CodePointRange{0xFF00, 0xFFEF},   // Halfwidth and Fullwidth Forms
    CodePointRange{0x16FE0, 0x16FFF}, // Ideographic Symbols and Punctuation
    // Kana Extended-B, Kana Supplement, Kana Extended-A, Small Kana Extension.
    CodePointRange{0x1AFF0, 0x1B16F},
    // Planes 2 and 3: CJK Unified Ideographs Extensions B to I, CJK Compatibility Ideographs
    // Supplement.
    CodePointRange{0x20000, 0x3FFFF},
};
constexpr std::array kCyrillic{CodePointRange{0x0400, 0x052F}}; // Cyrillic, Cyrillic Supplement
constexpr std::array kArmenian{CodePointRange{0x0530, 0x058F}};
constexpr std::array kHebrew{CodePointRange{0x0590, 0x05FF}};
constexpr std::array kArabic{
    // Arabic, Syriac, Arabic Supplement, Thaana, NKo, Samaritan, Mandaic, Syriac Supplement,
    // Arabic Extended-B, Arabic Extended-A.
    CodePointRange{0x0600, 0x08FF},
    CodePointRange{0xFB50, 0xFDFF}, // Arabic Presentation Forms-A
    CodePointRange{0xFE70, 0xFEFE}, // Arabic Presentation Forms-B (U+FEFF is not Arabic)
};
constexpr std::array kIndic{
    // Devanagari, Bengali, Gurmukhi, Gujarati, Oriya, Tamil, Telugu, Kannada, Malayalam, Sinhala.
    CodePointRange{0x0900, 0x0DFF},
    CodePointRange{0x0F00, 0x0FFF}, // Tibetan
};
constexpr std::array kThaiLao{CodePointRange{0x0E00, 0x0EFF}};

struct Group {
    MaskedScript script;
    std::string_view name;
    std::span<const CodePointRange> ranges;
};

constexpr std::array kGroups{
    Group{MaskedScript::Cjk, "cjk", kCjk},
    Group{MaskedScript::Cyrillic, "cyrillic", kCyrillic},
    Group{MaskedScript::Armenian, "armenian", kArmenian},
    Group{MaskedScript::Hebrew, "hebrew", kHebrew},
    Group{MaskedScript::Arabic, "arabic", kArabic},
    Group{MaskedScript::Indic, "indic", kIndic},
    Group{MaskedScript::ThaiLao, "thai-lao", kThaiLao},
};

const Group& group_of(MaskedScript script) {
    for (const Group& group : kGroups) {
        if (group.script == script) { return group; }
    }
    throw std::invalid_argument("unknown masked script group");
}

std::string accepted_values() {
    std::string out = "none, non-latin";
    for (const Group& group : kGroups) {
        out += ", ";
        out += group.name;
    }
    return out;
}

// The length a UTF-8 lead byte announces; 0 for a byte that never starts a character.
int sequence_length(unsigned char lead) noexcept {
    if (lead <= 0x7FU) { return 1; }
    if (lead >= 0xC2U && lead <= 0xDFU) { return 2; }
    if (lead >= 0xE0U && lead <= 0xEFU) { return 3; }
    if (lead >= 0xF0U && lead <= 0xF4U) { return 4; }
    return 0;
}

// The bytes that may follow at `index` (1..3) of a character with this lead: the shortest form
// and no surrogate, as the output decoder accepts them.
std::pair<unsigned, unsigned> continuation_bounds(unsigned char lead, int index) noexcept {
    if (index == 1) {
        if (lead == 0xE0U) { return {0xA0U, 0xBFU}; }
        if (lead == 0xEDU) { return {0x80U, 0x9FU}; }
        if (lead == 0xF0U) { return {0x90U, 0xBFU}; }
        if (lead == 0xF4U) { return {0x80U, 0x8FU}; }
    }
    return {0x80U, 0xBFU};
}

bool is_continuation(unsigned char byte) noexcept { return byte >= 0x80U && byte <= 0xBFU; }

class Excluded {
public:
    explicit Excluded(std::span<const MaskedScript> scripts) {
        for (const MaskedScript script : scripts) {
            const auto ranges = group_of(script).ranges;
            ranges_.insert(ranges_.end(), ranges.begin(), ranges.end());
        }
        std::sort(
            ranges_.begin(), ranges_.end(),
            [](const CodePointRange& a, const CodePointRange& b) { return a.first < b.first; });
    }

    [[nodiscard]] bool overlaps(char32_t first, char32_t last) const noexcept {
        return std::any_of(ranges_.begin(), ranges_.end(), [&](const CodePointRange& range) {
            return range.first <= last && first <= range.last;
        });
    }

private:
    std::vector<CodePointRange> ranges_;
};

bool token_allowed(std::string_view text, const Excluded& excluded) {
    const auto byte    = [&](std::size_t at) { return static_cast<unsigned char>(text[at]); };
    std::size_t offset = 0;
    while (offset < text.size() && is_continuation(byte(offset))) { ++offset; }
    while (offset < text.size()) {
        const unsigned char lead = byte(offset);
        const int length         = sequence_length(lead);
        if (length <= 1) {
            // ASCII, or a byte that is decoded alone as U+FFFD.
            ++offset;
            continue;
        }
        char32_t first = lead & (0x7FU >> static_cast<unsigned>(length));
        char32_t last  = first;
        int index      = 1;
        bool malformed = false;
        for (; index < length && offset + static_cast<std::size_t>(index) < text.size(); ++index) {
            const unsigned value          = byte(offset + static_cast<std::size_t>(index));
            const auto [minimum, maximum] = continuation_bounds(lead, index);
            if (value < minimum || value > maximum) {
                malformed = true;
                break;
            }
            first = (first << 6U) | (value & 0x3FU);
            last  = (last << 6U) | (value & 0x3FU);
        }
        if (malformed) {
            // U+FFFD for the bytes so far; the byte that broke the sequence starts the next one.
            offset += static_cast<std::size_t>(index);
            continue;
        }
        if (index < length) {
            // The token ends inside this character: any completion may follow.
            for (; index < length; ++index) {
                const auto [minimum, maximum] = continuation_bounds(lead, index);
                first                         = (first << 6U) | (minimum & 0x3FU);
                last                          = (last << 6U) | (maximum & 0x3FU);
            }
            return !excluded.overlaps(first, last);
        }
        if (excluded.overlaps(first, first)) { return false; }
        offset += static_cast<std::size_t>(length);
    }
    return true;
}

} // namespace

std::span<const CodePointRange> masked_script_ranges(MaskedScript script) noexcept {
    for (const Group& group : kGroups) {
        if (group.script == script) { return group.ranges; }
    }
    return {};
}

std::string_view masked_script_name(MaskedScript script) noexcept {
    for (const Group& group : kGroups) {
        if (group.script == script) { return group.name; }
    }
    return {};
}

std::vector<MaskedScript> parse_masked_scripts(std::string_view list) {
    if (list == "none") { return {}; }
    std::vector<MaskedScript> out;
    if (list == "non-latin") {
        for (const Group& group : kGroups) { out.push_back(group.script); }
        return out;
    }
    while (true) {
        const std::size_t comma     = list.find(',');
        const std::string_view name = list.substr(0, comma);
        const auto found            = std::find_if(kGroups.begin(), kGroups.end(),
                                                   [&](const Group& group) { return group.name == name; });
        if (found == kGroups.end()) {
            throw std::invalid_argument("--mask-scripts: unknown group '" + std::string(name) +
                                        "' (accepted: " + accepted_values() + ")");
        }
        if (std::find(out.begin(), out.end(), found->script) != out.end()) {
            throw std::invalid_argument("--mask-scripts: group '" + std::string(name) +
                                        "' given twice");
        }
        out.push_back(found->script);
        if (comma == std::string_view::npos) { break; }
        list.remove_prefix(comma + 1);
    }
    return out;
}

std::string format_masked_scripts(std::span<const MaskedScript> scripts) {
    if (scripts.empty()) { return "none"; }
    std::string out;
    for (const MaskedScript script : scripts) {
        if (!out.empty()) { out += ','; }
        out += masked_script_name(script);
    }
    return out;
}

std::vector<std::uint32_t>
script_token_mask(std::size_t token_domain, std::span<const MaskedScript> scripts,
                  const std::function<std::optional<std::string_view>(std::size_t)>& token_text) {
    const Excluded excluded(scripts);
    std::vector<std::uint32_t> words((token_domain + 31U) / 32U, 0U);
    for (std::size_t token = 0; token < token_domain; ++token) {
        const std::optional<std::string_view> text = token_text(token);
        if (!text || token_allowed(*text, excluded)) { words[token / 32U] |= 1U << (token % 32U); }
    }
    return words;
}

} // namespace ninfer::text
