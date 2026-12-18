#include "models/mistral5/frontend/tokenizer.h"

#include "text/unicode.h"

#include <nlohmann/json.hpp>
#include <utf8proc/utf8proc.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace ninfer::models::mistral5::frontend {
namespace {

using Json    = nlohmann::json;
namespace uni = ninfer::text::unicode_internal;

// The tekken pre-tokenization of tekken.json (config.pattern); tekken_word_end below is this
// expression written out, and the loader requires the exact text.
constexpr std::string_view kTekkenSplitPattern =
    R"tekken([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)tekken";

// The chat template and the output parser are those of tokenizer version v15.
constexpr std::string_view kTekkenVersion = "v15";

[[noreturn]] void reject(const std::string& what) {
    throw std::invalid_argument("tekken.json: " + what);
}

const Json& field(const Json& object, const char* name, Json::value_t type) {
    if (!object.is_object() || !object.contains(name) || object[name].type() != type) {
        reject(std::string("missing or mistyped field ") + name);
    }
    return object[name];
}

std::int64_t integer_field(const Json& object, const char* name) {
    if (!object.is_object() || !object.contains(name) || !object[name].is_number_integer()) {
        reject(std::string("missing or non-integer field ") + name);
    }
    return object[name].get<std::int64_t>();
}

std::string base64_decode(std::string_view text) {
    const auto value = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') { return c - 'A'; }
        if (c >= 'a' && c <= 'z') { return c - 'a' + 26; }
        if (c >= '0' && c <= '9') { return c - '0' + 52; }
        if (c == '+') { return 62; }
        if (c == '/') { return 63; }
        return -1;
    };
    if (text.size() % 4 != 0) { reject("token_bytes is not padded base64"); }
    std::string out;
    out.reserve(text.size() / 4 * 3);
    for (std::size_t i = 0; i < text.size(); i += 4) {
        std::uint32_t chunk = 0;
        int padding         = 0;
        for (std::size_t k = 0; k < 4; ++k) {
            const char c = text[i + k];
            if (c == '=' && i + 4 == text.size() && k >= 2) {
                ++padding;
                chunk <<= 6U;
                continue;
            }
            const int v = value(c);
            if (v < 0 || padding != 0) { reject("token_bytes is not base64"); }
            chunk = (chunk << 6U) | static_cast<std::uint32_t>(v);
        }
        out.push_back(static_cast<char>((chunk >> 16U) & 0xFFU));
        if (padding < 2) { out.push_back(static_cast<char>((chunk >> 8U) & 0xFFU)); }
        if (padding < 1) { out.push_back(static_cast<char>(chunk & 0xFFU)); }
    }
    return out;
}

// Character classes of the tekken expression, one bit each.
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

struct ClassifiedText {
    std::vector<std::size_t> offsets; // byte offset of each codepoint, plus text.size()
    std::vector<std::uint8_t> classes;
    std::vector<std::int32_t> values;

    explicit ClassifiedText(std::string_view input) {
        for (std::size_t offset = 0; offset < input.size();) {
            const uni::CodepointSpan cp =
                uni::utf8_codepoint_at(input, offset, "Tokenizer::encode input");
            offsets.push_back(offset);
            classes.push_back(char_class(cp.value));
            values.push_back(cp.value);
            offset += cp.length;
        }
        offsets.push_back(input.size());
    }

    [[nodiscard]] std::size_t size() const noexcept { return classes.size(); }

    [[nodiscard]] bool has(std::size_t i, std::uint8_t bits) const noexcept {
        return i < classes.size() && (classes[i] & bits) != 0;
    }

    [[nodiscard]] std::size_t run(std::size_t i, std::uint8_t bits) const noexcept {
        while (has(i, bits)) { ++i; }
        return i;
    }
};

// [^\r\n\p{L}\p{N}]
bool prefix_class(const ClassifiedText& t, std::size_t i) noexcept {
    return i < t.size() && !t.has(i, kNewline | kLetter | kNumber);
}

// [^\s\p{L}\p{N}]
bool punctuation_class(const ClassifiedText& t, std::size_t i) noexcept {
    return i < t.size() && !t.has(i, kSpace | kLetter | kNumber);
}

// Codepoint index after the tekken match starting at codepoint `begin`. The alternatives are tried
// in order, each with the backtracking of the leftmost-first regex engine resolved in closed form.
std::size_t tekken_word_end(const ClassifiedText& t, std::size_t begin) {
    const std::size_t prefixed = begin + 1;
    // 1: P? [Lu Lt Lm Lo M]* [Ll Lm Lo M]+
    for (const bool use_prefix : {true, false}) {
        if (use_prefix && !prefix_class(t, begin)) { continue; }
        const std::size_t start = use_prefix ? prefixed : begin;
        const std::size_t upper = t.run(start, kUpper);
        if (t.has(upper, kLower)) { return t.run(upper, kLower); }
        for (std::size_t k = upper; k > start; --k) {
            if (t.has(k - 1, kLower)) { return k; }
        }
    }
    // 2: P? [Lu Lt Lm Lo M]+ [Ll Lm Lo M]*
    for (const bool use_prefix : {true, false}) {
        if (use_prefix && !prefix_class(t, begin)) { continue; }
        const std::size_t start = use_prefix ? prefixed : begin;
        const std::size_t upper = t.run(start, kUpper);
        if (upper > start) { return t.run(upper, kLower); }
    }
    // 3: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})): the run of digits splits in threes from its end,
    // the first group taking the remainder (4: \p{N}{1,2} is never reached).
    if (t.has(begin, kNumber)) {
        const std::size_t digits = t.run(begin, kNumber) - begin;
        return begin + (digits - 1) % 3 + 1;
    }
    // 5: ' '? [^\s\p{L}\p{N}]+ [\r\n/]*
    {
        std::size_t start = begin;
        if (t.values[begin] == ' ' && punctuation_class(t, prefixed)) { start = prefixed; }
        if (punctuation_class(t, start)) {
            std::size_t end = start;
            while (punctuation_class(t, end)) { ++end; }
            while (end < t.size() && (t.has(end, kNewline) || t.values[end] == '/')) { ++end; }
            return end;
        }
    }
    // 6: \s*[\r\n]+   7: \s+(?!\S)   8: \s+
    if (t.has(begin, kSpace)) {
        const std::size_t end = t.run(begin, kSpace);
        for (std::size_t k = end; k > begin; --k) {
            if (t.has(k - 1, kNewline)) { return k; }
        }
        if (end == t.size() || end - begin == 1) { return end; }
        return end - 1;
    }
    // Every codepoint matches one alternative; kept for a character outside all classes.
    return prefixed;
}

bool is_stop_token_id(std::span<const int> stop_token_ids, int id) {
    return std::find(stop_token_ids.begin(), stop_token_ids.end(), id) != stop_token_ids.end();
}

ReasoningEffortSettings parse_reasoning_effort(const Json& root) {
    ReasoningEffortSettings settings;
    if (!root.contains("model_settings_builder") || root["model_settings_builder"].is_null()) {
        return settings;
    }
    const Json& builder = root["model_settings_builder"];
    if (!builder.is_object()) { reject("model_settings_builder must be an object"); }
    if (!builder.contains("reasoning_effort") || builder["reasoning_effort"].is_null()) {
        return settings;
    }
    const Json& effort = builder["reasoning_effort"];
    if (!effort.is_object() || effort.value("type", std::string{}) != "enum") {
        reject("model_settings_builder.reasoning_effort must be an enum builder");
    }
    settings.accepts_none = field(effort, "accepts_none", Json::value_t::boolean).get<bool>();
    for (const Json& value : field(effort, "values", Json::value_t::array)) {
        if (!value.is_string()) { reject("reasoning_effort values must be strings"); }
        settings.values.push_back(value.get<std::string>());
    }
    if (effort.contains("default") && !effort["default"].is_null()) {
        if (!effort["default"].is_string()) { reject("reasoning_effort default must be a string"); }
        settings.default_value = effort["default"].get<std::string>();
        if (std::find(settings.values.begin(), settings.values.end(), *settings.default_value) ==
            settings.values.end()) {
            reject("reasoning_effort default is not among its values");
        }
    }
    return settings;
}

} // namespace

Tokenizer::Tokenizer(std::string_view tekken_json) {
    if (tekken_json.empty()) { throw std::invalid_argument("tekken.json is empty"); }
    Json root;
    try {
        root = Json::parse(tekken_json);
    } catch (const Json::exception& error) {
        throw std::invalid_argument(std::string("malformed tekken.json: ") + error.what());
    }
    if (!root.is_object()) { reject("the document must be an object"); }
    const Json& config = field(root, "config", Json::value_t::object);
    if (field(config, "pattern", Json::value_t::string).get<std::string>() != kTekkenSplitPattern) {
        reject("config.pattern is not the tekken pre-tokenization this tokenizer implements");
    }
    version_ = field(config, "version", Json::value_t::string).get<std::string>();
    if (version_ != kTekkenVersion) {
        reject("config.version " + version_ + " is not " + std::string(kTekkenVersion));
    }
    const std::int64_t vocab_size  = integer_field(config, "default_vocab_size");
    const std::int64_t num_special = integer_field(config, "default_num_special_tokens");
    if (num_special <= 0 || vocab_size <= num_special || vocab_size > 4'000'000) {
        reject("config.default_vocab_size and default_num_special_tokens are out of range");
    }
    num_special_            = static_cast<std::size_t>(num_special);
    const std::size_t inner = static_cast<std::size_t>(vocab_size) - num_special_;
    decoded_token_bytes_.resize(static_cast<std::size_t>(vocab_size));

    const Json& specials = field(root, "special_tokens", Json::value_t::array);
    if (specials.size() > num_special_) { reject("more special_tokens than num_special_tokens"); }
    std::unordered_set<std::string> spellings;
    for (std::size_t index = 0; index < num_special_; ++index) {
        std::string spelling;
        if (index < specials.size()) {
            const Json& item = specials[index];
            if (integer_field(item, "rank") != static_cast<std::int64_t>(index)) {
                reject("special_tokens ranks must be 0, 1, ... in order");
            }
            spelling = field(item, "token_str", Json::value_t::string).get<std::string>();
        } else {
            spelling = "<SPECIAL_" + std::to_string(index) + ">";
        }
        if (spelling.empty() || !spellings.insert(spelling).second) {
            reject("special token spellings must be unique and not empty");
        }
        decoded_token_bytes_[index] = std::move(spelling);
    }

    const Json& vocab = field(root, "vocab", Json::value_t::array);
    if (vocab.size() < inner) { reject("vocab is shorter than default_vocab_size requires"); }
    for (std::size_t rank = 0; rank < inner; ++rank) {
        const Json& item = vocab[rank];
        if (integer_field(item, "rank") != static_cast<std::int64_t>(rank)) {
            reject("vocab ranks must be 0, 1, ... in order");
        }
        std::string bytes =
            base64_decode(field(item, "token_bytes", Json::value_t::string).get<std::string>());
        if (bytes.empty() ||
            (rank < 256 && (bytes.size() != 1 || static_cast<unsigned char>(bytes[0]) != rank))) {
            reject("vocab entry " + std::to_string(rank) + " has unexpected bytes");
        }
        decoded_token_bytes_[num_special_ + rank] = std::move(bytes);
    }
    ranks_.reserve(inner);
    for (std::size_t rank = 0; rank < inner; ++rank) {
        const std::string& bytes = decoded_token_bytes_[num_special_ + rank];
        if (!ranks_.emplace(std::string_view(bytes), static_cast<int>(rank)).second) {
            reject("vocab has two entries with equal bytes");
        }
    }
    for (std::size_t id = 0; id < num_special_; ++id) {
        special_candidates_[static_cast<unsigned char>(decoded_token_bytes_[id].front())].push_back(
            static_cast<int>(id));
    }
    bos_id_                 = require_special_token("<s>");
    eos_id_                 = require_special_token("</s>");
    default_stop_token_ids_ = {eos_id_};
    reasoning_effort_       = parse_reasoning_effort(root);
}

int Tokenizer::rank_of(std::string_view bytes) const {
    const auto found = ranks_.find(bytes);
    return found == ranks_.end() ? -1 : found->second;
}

void Tokenizer::append_piece(std::vector<int>& out, std::string_view piece) const {
    const int offset = static_cast<int>(num_special_);
    if (const int whole = rank_of(piece); whole >= 0) {
        out.push_back(whole + offset);
        return;
    }

    struct Node {
        std::size_t begin        = 0;
        std::size_t end          = 0;
        int previous             = -1;
        int next                 = -1;
        std::uint32_t generation = 0;
        bool live                = true;
    };

    struct Candidate {
        int rank                       = 0;
        int left                       = -1;
        int right                      = -1;
        std::uint32_t left_generation  = 0;
        std::uint32_t right_generation = 0;
    };

    // Lowest rank first, then the leftmost pair (node indices keep the byte order).
    const auto later = [](const Candidate& a, const Candidate& b) {
        return a.rank != b.rank ? a.rank > b.rank : a.left > b.left;
    };
    std::vector<Node> nodes(piece.size());
    for (std::size_t i = 0; i < piece.size(); ++i) {
        nodes[i] = Node{.begin    = i,
                        .end      = i + 1,
                        .previous = static_cast<int>(i) - 1,
                        .next     = i + 1 == piece.size() ? -1 : static_cast<int>(i + 1)};
    }
    std::priority_queue<Candidate, std::vector<Candidate>, decltype(later)> queue(later);
    const auto push = [&](int left) {
        if (left < 0) { return; }
        const Node& l = nodes[static_cast<std::size_t>(left)];
        if (l.next < 0) { return; }
        const Node& r  = nodes[static_cast<std::size_t>(l.next)];
        const int rank = rank_of(piece.substr(l.begin, r.end - l.begin));
        if (rank < 0) { return; }
        queue.push(Candidate{.rank             = rank,
                             .left             = left,
                             .right            = l.next,
                             .left_generation  = l.generation,
                             .right_generation = r.generation});
    };
    for (std::size_t i = 0; i + 1 < nodes.size(); ++i) { push(static_cast<int>(i)); }
    while (!queue.empty()) {
        const Candidate candidate = queue.top();
        queue.pop();
        Node& left  = nodes[static_cast<std::size_t>(candidate.left)];
        Node& right = nodes[static_cast<std::size_t>(candidate.right)];
        if (!left.live || !right.live || left.next != candidate.right ||
            left.generation != candidate.left_generation ||
            right.generation != candidate.right_generation) {
            continue;
        }
        left.end  = right.end;
        left.next = right.next;
        if (right.next >= 0) {
            nodes[static_cast<std::size_t>(right.next)].previous = candidate.left;
        }
        right.live = false;
        ++left.generation;
        ++right.generation;
        push(left.previous);
        push(candidate.left);
    }
    for (int index = 0; index >= 0; index = nodes[static_cast<std::size_t>(index)].next) {
        const Node& node = nodes[static_cast<std::size_t>(index)];
        const int rank   = rank_of(piece.substr(node.begin, node.end - node.begin));
        if (rank < 0) {
            throw std::logic_error("tekken merge produced a piece outside the vocabulary");
        }
        out.push_back(rank + offset);
    }
}

bool Tokenizer::append_ordinary(std::vector<int>& ids, std::string_view text,
                                std::size_t max_tokens) const {
    if (text.empty()) { return ids.size() < max_tokens; }
    const ClassifiedText classified(text);
    std::vector<int> word_tokens;
    for (std::size_t begin = 0; begin < classified.size();) {
        const std::size_t end       = tekken_word_end(classified, begin);
        const std::string_view word = text.substr(
            classified.offsets[begin], classified.offsets[end] - classified.offsets[begin]);
        word_tokens.clear();
        append_piece(word_tokens, word);
        for (const int token : word_tokens) {
            if (ids.size() >= max_tokens) { return false; }
            ids.push_back(token);
        }
        begin = end;
    }
    return ids.size() < max_tokens;
}

bool Tokenizer::append(std::vector<int>& ids, std::string_view text, std::size_t max_tokens) const {
    return append_ordinary(ids, text, max_tokens);
}

std::vector<int> Tokenizer::encode(std::string_view text, EncodeOptions options) const {
    std::vector<int> ids;
    if (options.max_tokens == 0) { return ids; }
    if (!options.parse_special_tokens) {
        (void)append_ordinary(ids, text, options.max_tokens);
        return ids;
    }
    std::size_t ordinary_begin = 0;
    std::size_t pos            = 0;
    while (pos < text.size()) {
        int match = -1;
        for (const int id : special_candidates_[static_cast<unsigned char>(text[pos])]) {
            const std::string& spelling = decoded_token_bytes_[static_cast<std::size_t>(id)];
            if ((match < 0 ||
                 spelling.size() > decoded_token_bytes_[static_cast<std::size_t>(match)].size()) &&
                text.compare(pos, spelling.size(), spelling) == 0) {
                match = id;
            }
        }
        if (match < 0) {
            ++pos;
            continue;
        }
        if (!append_ordinary(ids, text.substr(ordinary_begin, pos - ordinary_begin),
                             options.max_tokens)) {
            return ids;
        }
        ids.push_back(match);
        if (ids.size() >= options.max_tokens) { return ids; }
        pos += decoded_token_bytes_[static_cast<std::size_t>(match)].size();
        ordinary_begin = pos;
    }
    (void)append_ordinary(ids, text.substr(ordinary_begin), options.max_tokens);
    return ids;
}

std::string Tokenizer::decode(std::span<const int> ids, DecodeOptions options) const {
    std::string text;
    const std::size_t terminal_stop_index =
        (!ids.empty() && is_stop_token_id(options.stop_token_ids, ids.back())) ? ids.size() - 1
                                                                               : ids.size();
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i == terminal_stop_index) { continue; }
        text += decode_token_bytes(ids[i], options.skip_special_tokens);
    }
    text::Utf8Stream utf8;
    std::string valid = utf8.push(text);
    valid += utf8.finish();
    return valid;
}

DecodedTokenView Tokenizer::decoded_token(int id) const {
    if (!is_valid_token(id)) {
        throw std::out_of_range("Tokenizer::decode token id " + std::to_string(id) +
                                " is outside loaded vocabulary");
    }
    return DecodedTokenView{.bytes   = decoded_token_bytes_[static_cast<std::size_t>(id)],
                            .special = is_special_token(id)};
}

std::string_view Tokenizer::decode_token_bytes(int id, bool skip_special_tokens) const {
    const DecodedTokenView token = decoded_token(id);
    return skip_special_tokens && token.special ? std::string_view{} : token.bytes;
}

std::optional<int> Tokenizer::special_token_id(std::string_view content) const {
    if (content.empty()) { return std::nullopt; }
    for (const int id : special_candidates_[static_cast<unsigned char>(content.front())]) {
        if (decoded_token_bytes_[static_cast<std::size_t>(id)] == content) { return id; }
    }
    return std::nullopt;
}

int Tokenizer::require_special_token(std::string_view content) const {
    const std::optional<int> id = special_token_id(content);
    if (!id) {
        throw std::invalid_argument("tekken.json lacks the control token " + std::string(content));
    }
    return *id;
}

bool Tokenizer::is_special_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < num_special_;
}

bool Tokenizer::is_valid_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < decoded_token_bytes_.size();
}

bool Tokenizer::has_exact_token_domain(std::size_t size) const noexcept {
    return decoded_token_bytes_.size() == size;
}

std::string TokenStreamDecoder::push(int id, bool skip_special_tokens) {
    return push_bytes(tokenizer_->decode_token_bytes(id, skip_special_tokens));
}

std::string TokenStreamDecoder::push_bytes(std::string_view bytes) { return utf8_.push(bytes); }

std::string TokenStreamDecoder::finish() { return utf8_.finish(); }

} // namespace ninfer::models::mistral5::frontend
