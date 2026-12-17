#pragma once

// The JSON files of a Hugging Face tokenizer (tokenizer.json, tokenizer_config.json,
// generation_config.json) as the families' tokenizers read them: required fields, token ids, the
// BPE vocabulary and the end-of-sequence ids. Every rejection is std::invalid_argument naming the
// file (`label`). What a tokenizer supports of the pipeline and of the added tokens is its own.

#include <nlohmann/json.hpp>

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ninfer::text {

// The largest token id a tokenizer file may name.
inline constexpr std::int64_t kMaxTokenId = 1'000'000;

[[nodiscard]] nlohmann::json read_tokenizer_json(std::string_view contents, std::string_view label);

[[nodiscard]] const nlohmann::json& require_object_field(const nlohmann::json& object,
                                                         const char* field, std::string_view label);
[[nodiscard]] const nlohmann::json& require_array_field(const nlohmann::json& object,
                                                        const char* field, std::string_view label);
[[nodiscard]] std::string require_string_field(const nlohmann::json& object, const char* field,
                                               std::string_view label);
[[nodiscard]] bool require_bool_field(const nlohmann::json& object, const char* field,
                                      std::string_view label);

// A token id in [0, kMaxTokenId]; `field` names the value.
[[nodiscard]] int parse_token_id(const nlohmann::json& value, const char* field,
                                 std::string_view label);

// A key of tokenizer_config.json's added_tokens_decoder: a token id in canonical decimal.
[[nodiscard]] int parse_added_token_decoder_id(std::string_view key, std::string_view label);

struct BpeVocabulary {
    std::vector<std::string> id_to_token; // Byte-level symbols by id; ids without one stay empty.
    std::unordered_map<std::string, int> token_to_id;
    std::unordered_set<int> occupied_ids;
};

// model.vocab of a tokenizer.json model of type BPE: not empty, every id distinct.
[[nodiscard]] BpeVocabulary load_bpe_vocabulary(const nlohmann::json& model,
                                                std::string_view label);

// generation_config.json's eos_token_id: one id or a non-empty array of ids.
[[nodiscard]] std::vector<int> load_eos_token_ids(std::string_view generation_config_json);

} // namespace ninfer::text
