#include "text/o200k_tokenizer.h"

#include "text/bpe_merges.h"
#include "text/tokenizer_json.h"
#include "text/unicode.h"
#include "text/word_split.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace ninfer::text {
namespace {

using Json = nlohmann::json;

constexpr std::string_view kTokenizerLabel = "tokenizer.json";
constexpr std::string_view kConfigLabel    = "tokenizer_config.json";

[[noreturn]] void refuse(const O200kTokenizerRules& rules, const char* field,
                         const char* detail = "") {
    throw std::invalid_argument(std::string("tokenizer.json ") + field +
                                " is not supported by the " + std::string(rules.model) +
                                " tokenizer" + detail);
}

void validate_pipeline(const O200kTokenizerRules& rules, const Json& root, const Json& model) {
    const auto require = [&](bool valid, const char* field) {
        if (!valid) { refuse(rules, field); }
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
                split["pattern"].value("Regex", std::string{}) == kO200kWords.pattern &&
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
// makes: it must be absent, ByteLevel, or with a bos token the TemplateProcessing that prepends it.
void validate_post_processor(const O200kTokenizerRules& rules, const Json& root,
                             const std::string& bos, int bos_id) {
    if (!root.contains("post_processor") || root["post_processor"].is_null()) { return; }
    const Json& post = root["post_processor"];
    if (post.is_object() && post.value("type", std::string{}) == "ByteLevel") { return; }
    if (!rules.has_bos_token) { refuse(rules, "post_processor"); }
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
        refuse(rules, "post_processor", ": only one that prepends the bos token");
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

AddedToken parse_added_token(int id, const Json& item, std::string_view label) {
    if (!item.is_object()) {
        throw std::invalid_argument("added token item must be object in " + std::string(label));
    }
    AddedToken token;
    token.id               = id;
    token.content          = require_string_field(item, "content", label);
    const bool single_word = require_bool_field(item, "single_word", label);
    const bool lstrip      = require_bool_field(item, "lstrip", label);
    const bool rstrip      = require_bool_field(item, "rstrip", label);
    const bool normalized  = require_bool_field(item, "normalized", label);
    token.special          = require_bool_field(item, "special", label);
    if (token.content.empty()) {
        throw std::invalid_argument("added token content must not be empty in " +
                                    std::string(label));
    }
    // With no normalizer, normalized=true would still split identically; the flags that change
    // matching are rejected.
    if (single_word || lstrip || rstrip || normalized) {
        throw std::invalid_argument("Tokenizer only supports added tokens with single_word=false, "
                                    "lstrip=false, rstrip=false, and normalized=false in " +
                                    std::string(label));
    }
    return token;
}

void check_extra_special_tokens(const Json& config, const std::vector<AddedToken>& tokens) {
    if (!config.contains("extra_special_tokens")) { return; }
    for (const Json& item : require_array_field(config, "extra_special_tokens", kConfigLabel)) {
        const std::string content = item.is_object() && item.contains("content")
                                        ? item["content"].get<std::string>()
                                        : item.get<std::string>();
        const auto found          = std::ranges::find(tokens, content, &AddedToken::content);
        if (found == tokens.end() || !found->special) {
            throw std::invalid_argument("tokenizer_config.json extra_special_tokens entry " +
                                        content + " is not an added special token");
        }
    }
}

// added_tokens of tokenizer.json, then added_tokens_decoder of tokenizer_config.json, which must
// agree on shared ids; the result is sorted by id.
std::vector<AddedToken> load_added_tokens(const O200kTokenizerRules& rules, const Json& root,
                                          const Json& config, std::vector<std::string>& id_to_token,
                                          const BpeVocabulary& vocab) {
    std::vector<AddedToken> tokens;
    std::unordered_map<int, std::size_t> by_id;
    std::unordered_set<std::string> contents;
    const auto add = [&](AddedToken token, std::string_view source) {
        if (const auto existing = by_id.find(token.id); existing != by_id.end()) {
            const AddedToken& known = tokens[existing->second];
            if (known.content != token.content || known.special != token.special) {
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
    for (const Json& item : require_array_field(root, "added_tokens", kTokenizerLabel)) {
        if (!item.is_object() || !item.contains("id")) {
            throw std::invalid_argument("missing field added_tokens.id in tokenizer.json");
        }
        const int id = parse_token_id(item.at("id"), "added_tokens.id", kTokenizerLabel);
        add(parse_added_token(id, item, kTokenizerLabel), kTokenizerLabel);
    }
    if (rules.requires_added_tokens_decoder || config.contains("added_tokens_decoder")) {
        for (const auto& item :
             require_object_field(config, "added_tokens_decoder", kConfigLabel).items()) {
            const int id = parse_added_token_decoder_id(item.key(), kConfigLabel);
            add(parse_added_token(id, item.value(), kConfigLabel), kConfigLabel);
        }
    }
    std::ranges::sort(tokens, {}, &AddedToken::id);
    if (rules.checks_extra_special_tokens) { check_extra_special_tokens(config, tokens); }
    return tokens;
}

} // namespace

O200kTokenizer::O200kTokenizer(const O200kTokenizerRules& rules, TokenizerResources resources) {
    if (resources.tokenizer_json.empty() || resources.tokenizer_config_json.empty() ||
        resources.generation_config_json.empty()) {
        throw std::invalid_argument("tokenizer resources are empty");
    }
    const Json root   = read_tokenizer_json(resources.tokenizer_json, kTokenizerLabel);
    const Json config = read_tokenizer_json(resources.tokenizer_config_json, kConfigLabel);
    const Json& model = require_object_field(root, "model", kTokenizerLabel);
    validate_pipeline(rules, root, model);

    BpeVocabulary vocab  = load_bpe_vocabulary(model, kTokenizerLabel);
    decoded_token_bytes_ = std::move(vocab.id_to_token);
    added_tokens_        = load_added_tokens(rules, root, config, decoded_token_bytes_, vocab);
    valid_token_ids_.assign(decoded_token_bytes_.size(), false);
    special_token_ids_.assign(decoded_token_bytes_.size(), false);
    for (const int id : vocab.occupied_ids) {
        auto& bytes = decoded_token_bytes_[static_cast<std::size_t>(id)];
        bytes       = decode_byte_level_token(bytes, "Tokenizer token id " + std::to_string(id));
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
    bpe_merge_rules_ = load_bpe_merges(require_array_field(model, "merges", kTokenizerLabel),
                                       kTokenizerLabel, vocab.token_to_id);
    byte_token_ids_  = byte_level_token_ids(vocab.token_to_id);
    if (std::ranges::find(byte_token_ids_, -1) != byte_token_ids_.end()) {
        throw std::invalid_argument("tokenizer.json vocabulary lacks a byte-level symbol");
    }
    default_stop_token_ids_ = load_eos_token_ids(resources.generation_config_json);
    if (rules.has_bos_token) {
        bos_token_     = config_token(config, "bos_token");
        const auto bos = added_token_id(bos_token_);
        if (!bos || !is_special_token(*bos)) {
            throw std::invalid_argument("tokenizer_config.json bos_token " + bos_token_ +
                                        " is not an added special token");
        }
        bos_token_id_ = *bos;
    }
    validate_post_processor(rules, root, bos_token_, bos_token_id_);
}

bool O200kTokenizer::append_ordinary(std::vector<int>& ids, std::string_view text,
                                     std::size_t max_tokens) const {
    WordSplitter words(text, kO200kWords);
    std::vector<BpeToken> word_tokens;
    for (std::string_view word = words.next(); !word.empty(); word = words.next()) {
        word_tokens.clear();
        if (const auto whole = bytes_to_id_.find(std::string(word)); whole != bytes_to_id_.end()) {
            word_tokens.push_back({.id = whole->second, .end = word.size()});
        } else {
            append_bpe_word(word_tokens, word, bpe_merge_rules_, byte_token_ids_);
        }
        for (const BpeToken& token : word_tokens) {
            ids.push_back(token.id);
            if (ids.size() == max_tokens) { return false; }
        }
    }
    return true;
}

std::vector<int> O200kTokenizer::encode(std::string_view text, EncodeOptions options,
                                        std::span<const ByteSpan> literal_spans) const {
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
                !overlaps(literal_spans, pos, pos + token.content.size())) {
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

std::string O200kTokenizer::decode(std::span<const int> ids, DecodeOptions options) const {
    std::string text = decoded_bytes(*this, ids, options);
    (void)unicode_internal::utf8_codepoints(text, "Tokenizer::decode reconstructed output");
    return text;
}

DecodedTokenView O200kTokenizer::decoded_token(int id) const {
    if (!is_valid_token(id)) {
        throw std::out_of_range("Tokenizer::decode token id " + std::to_string(id) +
                                " is outside loaded vocabulary");
    }
    const auto index = static_cast<std::size_t>(id);
    return DecodedTokenView{.bytes   = decoded_token_bytes_[index],
                            .special = special_token_ids_[index]};
}

std::string_view O200kTokenizer::decode_token_bytes(int id, bool skip_special_tokens) const {
    const DecodedTokenView token = decoded_token(id);
    return skip_special_tokens && token.special ? std::string_view{} : token.bytes;
}

std::optional<int> O200kTokenizer::added_token_id(std::string_view content) const {
    for (const AddedToken& token : added_tokens_) {
        if (token.content == content) { return token.id; }
    }
    return std::nullopt;
}

bool O200kTokenizer::is_special_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < special_token_ids_.size() &&
           special_token_ids_[static_cast<std::size_t>(id)];
}

bool O200kTokenizer::is_valid_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < valid_token_ids_.size() &&
           valid_token_ids_[static_cast<std::size_t>(id)];
}

bool O200kTokenizer::has_exact_token_domain(std::size_t size) const noexcept {
    return valid_token_ids_.size() == size &&
           std::ranges::find(valid_token_ids_, false) == valid_token_ids_.end();
}

} // namespace ninfer::text
