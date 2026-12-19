#include "models/glimmer/frontend/tokenizer.h"

#include "text/bpe_merges.h"
#include "text/tokenizer_json.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>
#include <utf8proc/utf8proc.h>

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ninfer::models::glimmer::frontend {
namespace {

using Json    = nlohmann::json;
namespace uni = ninfer::text::unicode_internal;
using text::parse_added_token_decoder_id;
using text::parse_token_id;
using text::require_array_field;
using text::require_bool_field;
using text::require_object_field;
using text::require_string_field;

// The o200k pre-tokenization (tokenizer.json pre_tokenizer.pretokenizers[0]).
// o200k_word_end below is this expression written out; the loader requires the exact text.
constexpr std::string_view kO200kSplitPattern =
    R"o200k([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)o200k";

void validate_pipeline(const Json& root, const Json& model) {
    const auto require = [](bool valid, const char* field) {
        if (!valid) {
            throw std::invalid_argument(std::string("tokenizer.json ") + field +
                                        " is not supported by the Muse Glimmer tokenizer");
        }
    };
    const auto type = [](const Json& value, const char* name) {
        return value.is_object() && value.contains("type") && value["type"] == name;
    };
    require(!root.contains("normalizer") || root["normalizer"].is_null(), "normalizer");
    require(root.contains("pre_tokenizer"), "pre_tokenizer");
    const auto& pre = root["pre_tokenizer"];
    require(type(pre, "Sequence") && pre.contains("pretokenizers") &&
                pre["pretokenizers"].is_array() && pre["pretokenizers"].size() == 2,
            "pre_tokenizer");
    const auto& split = pre["pretokenizers"][0];
    const auto& bytes = pre["pretokenizers"][1];
    require(type(split, "Split") && split.contains("pattern") && split["pattern"].is_object() &&
                split["pattern"].value("Regex", std::string{}) == kO200kSplitPattern &&
                split.value("behavior", std::string{}) == "Isolated" &&
                split.value("invert", Json(false)) == false,
            "pre_tokenizer.Split");
    require(type(bytes, "ByteLevel") && bytes.value("add_prefix_space", Json(true)) == false &&
                bytes.value("use_regex", Json(true)) == false,
            "pre_tokenizer.ByteLevel");
    require(root.contains("decoder") && type(root["decoder"], "ByteLevel"), "decoder");
    if (model.contains("dropout") && !model["dropout"].is_null()) {
        require(model["dropout"].is_number() && model["dropout"] == 0, "model.dropout");
    }
    for (const char* field : {"continuing_subword_prefix", "end_of_word_suffix", "unk_token"}) {
        require(!model.contains(field) || model[field].is_null() || model[field] == "", field);
    }
    require(model.value("byte_fallback", Json(false)) == false, "model.byte_fallback");
    require(model.value("ignore_merges", Json(false)) == true, "model.ignore_merges");
}

// The post-processor runs only for an encoding with added special tokens, which encode never
// makes: it must be absent, ByteLevel, or the TemplateProcessing that prepends the bos.
void validate_post_processor(const Json& root, const std::string& bos, int bos_id) {
    if (!root.contains("post_processor") || root["post_processor"].is_null()) { return; }
    const Json& post = root["post_processor"];
    if (post.is_object() && post.value("type", std::string{}) == "ByteLevel") { return; }
    const auto special = [&](int type_id) {
        return Json{{"SpecialToken", {{"id", bos}, {"type_id", type_id}}}};
    };
    const auto sequence = [](const char* id, int type_id) {
        return Json{{"Sequence", {{"id", id}, {"type_id", type_id}}}};
    };
    const Json single = Json::array({special(0), sequence("A", 0)});
    const Json pair   = Json::array({special(0), sequence("A", 0), special(1), sequence("B", 1)});
    const Json tokens = {{bos, {{"id", bos}, {"ids", {bos_id}}, {"tokens", {bos}}}}};
    if (!post.is_object() || post.value("type", std::string{}) != "TemplateProcessing" ||
        post.value("single", Json()) != single || post.value("pair", Json()) != pair ||
        post.value("special_tokens", Json()) != tokens) {
        throw std::invalid_argument("tokenizer.json post_processor is not supported by the Muse "
                                    "Glimmer tokenizer: only one that prepends the bos token");
    }
}

// A special token of tokenizer_config.json: a string or an object with its content.
std::string config_token(const Json& config, const char* field) {
    if (!config.contains(field)) {
        throw std::invalid_argument(std::string("missing field ") + field +
                                    " in tokenizer_config.json");
    }
    const Json& value = config[field];
    if (value.is_string()) { return value.get<std::string>(); }
    if (value.is_object() && value.contains("content") && value["content"].is_string()) {
        return value["content"].get<std::string>();
    }
    throw std::invalid_argument(std::string("tokenizer_config.json ") + field +
                                " must be a string or an object with a content string");
}

AddedToken parse_added_token_fields(int id, const Json& item, std::string_view label) {
    if (!item.is_object()) {
        throw std::invalid_argument("added token item must be object in " + std::string(label));
    }
    AddedToken token;
    token.id          = id;
    token.content     = require_string_field(item, "content", label);
    token.single_word = require_bool_field(item, "single_word", label);
    token.lstrip      = require_bool_field(item, "lstrip", label);
    token.rstrip      = require_bool_field(item, "rstrip", label);
    token.normalized  = require_bool_field(item, "normalized", label);
    token.special     = require_bool_field(item, "special", label);
    if (token.content.empty()) {
        throw std::invalid_argument("added token content must not be empty in " +
                                    std::string(label));
    }
    // With no normalizer, normalized=true would still split identically; the flags that change
    // matching are rejected.
    if (token.single_word || token.lstrip || token.rstrip || token.normalized) {
        throw std::invalid_argument("Tokenizer only supports added tokens with single_word=false, "
                                    "lstrip=false, rstrip=false, and normalized=false in " +
                                    std::string(label));
    }
    return token;
}

bool same_added_token(const AddedToken& lhs, const AddedToken& rhs) noexcept {
    return lhs.id == rhs.id && lhs.content == rhs.content && lhs.single_word == rhs.single_word &&
           lhs.lstrip == rhs.lstrip && lhs.rstrip == rhs.rstrip &&
           lhs.normalized == rhs.normalized && lhs.special == rhs.special;
}

// added_tokens of tokenizer.json, then added_tokens_decoder of tokenizer_config.json when it has
// one, which must agree on shared ids; the result is sorted by id. Every entry of
// tokenizer_config.json extra_special_tokens must be an added special token.
std::vector<AddedToken> load_added_tokens(const Json& root, const Json& config,
                                          std::vector<std::string>& id_to_token,
                                          const text::BpeVocabulary& vocab) {
    constexpr std::string_view label        = "tokenizer.json";
    constexpr std::string_view config_label = "tokenizer_config.json";
    std::vector<AddedToken> tokens;
    std::unordered_map<int, std::size_t> by_id;
    std::unordered_set<std::string> contents;
    const auto add = [&](AddedToken token, std::string_view source) {
        if (const auto existing = by_id.find(token.id); existing != by_id.end()) {
            if (!same_added_token(tokens[existing->second], token)) {
                throw std::invalid_argument("conflicting added-token definition for id " +
                                            std::to_string(token.id) + " in " +
                                            std::string(source));
            }
            return;
        }
        if (vocab.occupied_ids.contains(token.id) || vocab.token_to_id.contains(token.content) ||
            !contents.insert(token.content).second) {
            throw std::invalid_argument("added token " + token.content +
                                        " overlaps the vocabulary or another added token in " +
                                        std::string(source));
        }
        const auto index = static_cast<std::size_t>(token.id);
        if (index >= id_to_token.size()) { id_to_token.resize(index + 1); }
        id_to_token[index] = token.content;
        by_id.emplace(token.id, tokens.size());
        tokens.push_back(std::move(token));
    };
    for (const Json& item : require_array_field(root, "added_tokens", label)) {
        if (!item.is_object() || !item.contains("id")) {
            throw std::invalid_argument("missing field added_tokens.id in tokenizer.json");
        }
        add(parse_added_token_fields(parse_token_id(item.at("id"), "added_tokens.id", label), item,
                                     label),
            label);
    }
    if (config.contains("added_tokens_decoder")) {
        for (const auto& item :
             require_object_field(config, "added_tokens_decoder", config_label).items()) {
            add(parse_added_token_fields(parse_added_token_decoder_id(item.key(), config_label),
                                         item.value(), config_label),
                config_label);
        }
    }
    std::sort(tokens.begin(), tokens.end(),
              [](const AddedToken& lhs, const AddedToken& rhs) { return lhs.id < rhs.id; });
    if (config.contains("extra_special_tokens")) {
        const Json& extra = require_array_field(config, "extra_special_tokens", config_label);
        for (const Json& item : extra) {
            const std::string content = item.is_object() && item.contains("content")
                                            ? item["content"].get<std::string>()
                                            : item.get<std::string>();
            const auto found =
                std::find_if(tokens.begin(), tokens.end(),
                             [&](const AddedToken& token) { return token.content == content; });
            if (found == tokens.end() || !found->special) {
                throw std::invalid_argument("tokenizer_config.json extra_special_tokens entry " +
                                            content + " is not an added special token");
            }
        }
    }
    return tokens;
}

// Character classes of the o200k expression, one bit each.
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
    std::string_view text;
    std::vector<std::size_t> offsets; // byte offset of each codepoint, plus text.size()
    std::vector<std::uint8_t> classes;
    std::vector<std::int32_t> values;

    explicit ClassifiedText(std::string_view input) : text(input) {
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
bool contraction_prefix_class(const ClassifiedText& t, std::size_t i) noexcept {
    return i < t.size() && !t.has(i, kNewline | kLetter | kNumber);
}

// [^\s\p{L}\p{N}]
bool punctuation_class(const ClassifiedText& t, std::size_t i) noexcept {
    return i < t.size() && !t.has(i, kSpace | kLetter | kNumber);
}

// (?i:'s|'t|'re|'ve|'m|'ll|'d)? after a letter run ending at i.
std::size_t contraction_end(const ClassifiedText& t, std::size_t i) noexcept {
    if (i >= t.size() || t.values[i] != '\'') { return i; }
    const auto lower = [&](std::size_t k) -> std::int32_t {
        if (k >= t.size()) { return 0; }
        const std::int32_t cp = t.values[k];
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

// Codepoint index after the o200k match starting at codepoint `begin`. The alternatives are tried
// in order, each with the backtracking of the leftmost-first regex engine resolved in closed form.
std::size_t o200k_word_end(const ClassifiedText& t, std::size_t begin) {
    const std::size_t prefixed = begin + 1;
    // 1: P? [Lu Lt Lm Lo M]* [Ll Lm Lo M]+ contraction?
    for (const bool use_prefix : {true, false}) {
        if (use_prefix && !contraction_prefix_class(t, begin)) { continue; }
        const std::size_t start = use_prefix ? prefixed : begin;
        const std::size_t upper = t.run(start, kUpper);
        if (t.has(upper, kLower)) { return contraction_end(t, t.run(upper, kLower)); }
        for (std::size_t k = upper; k > start; --k) {
            if (t.has(k - 1, kLower)) { return contraction_end(t, k); }
        }
    }
    // 2: P? [Lu Lt Lm Lo M]+ [Ll Lm Lo M]* contraction?
    for (const bool use_prefix : {true, false}) {
        if (use_prefix && !contraction_prefix_class(t, begin)) { continue; }
        const std::size_t start = use_prefix ? prefixed : begin;
        const std::size_t upper = t.run(start, kUpper);
        if (upper > start) { return contraction_end(t, t.run(upper, kLower)); }
    }
    // 3: \p{N}{1,3}
    if (t.has(begin, kNumber)) {
        std::size_t end = begin;
        while (end < begin + 3 && t.has(end, kNumber)) { ++end; }
        return end;
    }
    // 4: ' '? [^\s\p{L}\p{N}]+ [\r\n/]*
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
    // 5: \s*[\r\n]+   6: \s+(?!\S)   7: \s+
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

} // namespace

Tokenizer::Tokenizer(TokenizerResources resources) {
    if (resources.tokenizer_json.empty() || resources.tokenizer_config_json.empty() ||
        resources.generation_config_json.empty()) {
        throw std::invalid_argument("tokenizer resources are empty");
    }
    const Json root = text::read_tokenizer_json(resources.tokenizer_json, "tokenizer.json");
    const Json config =
        text::read_tokenizer_json(resources.tokenizer_config_json, "tokenizer_config.json");
    const Json& model = require_object_field(root, "model", "tokenizer.json");
    validate_pipeline(root, model);

    text::BpeVocabulary vocab = text::load_bpe_vocabulary(model, "tokenizer.json");
    decoded_token_bytes_      = std::move(vocab.id_to_token);
    added_tokens_             = load_added_tokens(root, config, decoded_token_bytes_, vocab);
    valid_token_ids_.assign(decoded_token_bytes_.size(), false);
    special_token_ids_.assign(decoded_token_bytes_.size(), false);
    for (const int id : vocab.occupied_ids) {
        auto& bytes = decoded_token_bytes_[static_cast<std::size_t>(id)];
        bytes = text::decode_byte_level_token(bytes, "Tokenizer token id " + std::to_string(id));
        valid_token_ids_[static_cast<std::size_t>(id)] = true;
    }
    bytes_to_id_.reserve(vocab.occupied_ids.size());
    for (const int id : vocab.occupied_ids) {
        if (!bytes_to_id_.emplace(decoded_token_bytes_[static_cast<std::size_t>(id)], id).second) {
            throw std::invalid_argument(
                "tokenizer.json vocabulary has two tokens with equal bytes");
        }
    }
    for (std::size_t index = 0; index < added_tokens_.size(); ++index) {
        const AddedToken& token                                = added_tokens_[index];
        valid_token_ids_[static_cast<std::size_t>(token.id)]   = true;
        special_token_ids_[static_cast<std::size_t>(token.id)] = token.special;
        added_token_candidates_[static_cast<unsigned char>(token.content.front())].push_back(index);
    }
    bpe_merge_rules_ = text::load_bpe_merges(require_array_field(model, "merges", "tokenizer.json"),
                                             "tokenizer.json", vocab.token_to_id);
    byte_token_ids_  = text::byte_level_token_ids(vocab.token_to_id);
    if (std::find(byte_token_ids_.begin(), byte_token_ids_.end(), -1) != byte_token_ids_.end()) {
        throw std::invalid_argument("tokenizer.json vocabulary lacks a byte-level symbol");
    }
    default_stop_token_ids_ = text::load_eos_token_ids(resources.generation_config_json);
    bos_token_              = config_token(config, "bos_token");
    const auto bos          = added_token_id(bos_token_);
    if (!bos || !is_special_token(*bos)) {
        throw std::invalid_argument("tokenizer_config.json bos_token " + bos_token_ +
                                    " is not an added special token");
    }
    bos_token_id_ = *bos;
    validate_post_processor(root, bos_token_, bos_token_id_);
}

bool Tokenizer::append_ordinary(std::vector<int>& ids, std::string_view text,
                                std::size_t max_tokens) const {
    if (text.empty()) { return true; }
    const ClassifiedText classified(text);
    std::vector<text::BpeToken> word_tokens;
    for (std::size_t begin = 0; begin < classified.size();) {
        const std::size_t end       = o200k_word_end(classified, begin);
        const std::string_view word = text.substr(
            classified.offsets[begin], classified.offsets[end] - classified.offsets[begin]);
        word_tokens.clear();
        if (const auto whole = bytes_to_id_.find(std::string(word)); whole != bytes_to_id_.end()) {
            word_tokens.push_back({.id = whole->second, .end = word.size()});
        } else {
            text::append_bpe_word(word_tokens, word, bpe_merge_rules_, byte_token_ids_);
        }
        for (const text::BpeToken& token : word_tokens) {
            ids.push_back(token.id);
            if (ids.size() == max_tokens) { return false; }
        }
        begin = end;
    }
    return true;
}

std::vector<int> Tokenizer::encode(std::string_view text, EncodeOptions options,
                                   std::span<const text::ByteSpan> literal_spans) const {
    std::size_t previous_end = 0;
    for (const auto span : literal_spans) {
        if (span.begin < previous_end || span.begin >= span.end || span.end > text.size()) {
            throw std::invalid_argument(
                "Tokenizer literal spans must be ordered disjoint input ranges");
        }
        previous_end = span.end;
    }
    std::vector<int> ids;
    if (options.max_tokens == 0) { return ids; }
    if (!options.parse_added_tokens) {
        (void)append_ordinary(ids, text, options.max_tokens);
        return ids;
    }
    std::size_t ordinary_begin = 0;
    std::size_t pos            = 0;
    while (pos < text.size()) {
        const AddedToken* match = nullptr;
        for (const std::size_t index :
             added_token_candidates_[static_cast<unsigned char>(text[pos])]) {
            const AddedToken& token = added_tokens_[index];
            if ((match == nullptr || token.content.size() > match->content.size()) &&
                token.content.size() <= text.size() - pos &&
                text.compare(pos, token.content.size(), token.content) == 0 &&
                !text::overlaps(literal_spans, pos, pos + token.content.size())) {
                match = &token;
            }
        }
        if (match == nullptr) {
            ++pos;
            continue;
        }
        if (!append_ordinary(ids, text.substr(ordinary_begin, pos - ordinary_begin),
                             options.max_tokens)) {
            return ids;
        }
        ids.push_back(match->id);
        if (ids.size() == options.max_tokens) { return ids; }
        pos += match->content.size();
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
    (void)uni::utf8_codepoints(text, "Tokenizer::decode reconstructed output");
    return text;
}

DecodedTokenView Tokenizer::decoded_token(int id) const {
    if (!is_valid_token(id)) {
        throw std::out_of_range("Tokenizer::decode token id " + std::to_string(id) +
                                " is outside loaded vocabulary");
    }
    const auto index = static_cast<std::size_t>(id);
    return DecodedTokenView{.bytes   = decoded_token_bytes_[index],
                            .special = special_token_ids_[index]};
}

std::string_view Tokenizer::decode_token_bytes(int id, bool skip_special_tokens) const {
    const DecodedTokenView token = decoded_token(id);
    return skip_special_tokens && token.special ? std::string_view{} : token.bytes;
}

std::optional<int> Tokenizer::added_token_id(std::string_view content) const {
    for (const AddedToken& token : added_tokens_) {
        if (token.content == content) { return token.id; }
    }
    return std::nullopt;
}

bool Tokenizer::is_special_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < special_token_ids_.size() &&
           special_token_ids_[static_cast<std::size_t>(id)];
}

bool Tokenizer::is_valid_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < valid_token_ids_.size() &&
           valid_token_ids_[static_cast<std::size_t>(id)];
}

bool Tokenizer::has_exact_token_domain(std::size_t size) const noexcept {
    return valid_token_ids_.size() == size &&
           std::find(valid_token_ids_.begin(), valid_token_ids_.end(), false) ==
               valid_token_ids_.end();
}

std::string TokenStreamDecoder::push(int id, bool skip_special_tokens) {
    return push_bytes(tokenizer_->decode_token_bytes(id, skip_special_tokens));
}

std::string TokenStreamDecoder::push_bytes(std::string_view bytes) { return utf8_.push(bytes); }

std::string TokenStreamDecoder::finish() { return utf8_.finish(); }

} // namespace ninfer::models::glimmer::frontend
