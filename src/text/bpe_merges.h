#pragma once

// model.merges of a Hugging Face tokenizer.json into the merge table of text/bpe.h.

#include "text/bpe.h"

#include <nlohmann/json.hpp>

#include <string>
#include <string_view>
#include <unordered_map>

namespace ninfer::text {

// model.merges ("left right" strings or [left, right] pairs) in rank order over the vocabulary
// `token_to_id`. Throws std::invalid_argument for a malformed or duplicate pair and for a symbol
// outside the vocabulary; `label` names the file.
[[nodiscard]] BpeMergeTable
load_bpe_merges(const nlohmann::json& merges, std::string_view label,
                const std::unordered_map<std::string, int>& token_to_id);

} // namespace ninfer::text
