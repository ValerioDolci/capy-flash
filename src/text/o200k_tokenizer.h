#pragma once

// The tokenizer of the checkpoints whose tokenizer.json is byte-level BPE over the o200k
// pre-tokenization (text/word_split.h).

#include "text/bpe.h"
#include "text/byte_span.h"
#include "text/decoded_token.h"

#include <array>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ninfer::text {

// What a model's tokenizer files must hold beyond the common pipeline. A file that does not match
// is refused at load.
struct O200kTokenizerRules {
    // The model, in the messages of a refusal.
    std::string_view model;
    // tokenizer_config.json must carry added_tokens_decoder.
    bool requires_added_tokens_decoder = false;
    // Every entry of tokenizer_config.json's extra_special_tokens must be an added special token.
    bool checks_extra_special_tokens = false;
    // tokenizer_config.json names a bos_token, an added special token (bos_token()), and the
    // post-processor may be the TemplateProcessing that prepends it.
    bool has_bos_token = false;
};

struct TokenizerResources {
    std::string_view tokenizer_json;
    std::string_view tokenizer_config_json;
    std::string_view generation_config_json;
};

struct AddedToken {
    int id = -1;
    std::string content;
    bool special = false;
};

struct EncodeOptions {
    bool parse_added_tokens = true;
    std::size_t max_tokens  = std::numeric_limits<std::size_t>::max();
};

// Byte-level BPE without a normalizer: added tokens are split out first (leftmost-longest), the
// words of the text between them that are in the vocabulary are one token (ignore_merges) and the
// others merge. encode() never adds a bos token, as Hugging Face with add_special_tokens=False.
class O200kTokenizer {
public:
    // std::invalid_argument when the files describe another tokenizer.
    O200kTokenizer(const O200kTokenizerRules& rules, TokenizerResources resources);

    // Literal spans suppress added-token recognition: their bytes are encoded as ordinary text
    // together with the ordinary text around them.
    [[nodiscard]] std::vector<int> encode(std::string_view text, EncodeOptions options = {},
                                          std::span<const ByteSpan> literal_spans = {}) const;
    // std::invalid_argument when the ids do not spell valid UTF-8.
    [[nodiscard]] std::string decode(std::span<const int> ids, DecodeOptions options = {}) const;
    [[nodiscard]] DecodedTokenView decoded_token(int id) const;
    [[nodiscard]] std::string_view decode_token_bytes(int id,
                                                      bool skip_special_tokens = false) const;
    // Id of an added token by its exact content.
    [[nodiscard]] std::optional<int> added_token_id(std::string_view content) const;

    // With O200kTokenizerRules::has_bos_token; otherwise empty and -1.
    [[nodiscard]] const std::string& bos_token() const noexcept { return bos_token_; }

    [[nodiscard]] int bos_token_id() const noexcept { return bos_token_id_; }

    // generation_config.json's end-of-sequence ids.
    [[nodiscard]] const std::vector<int>& default_stop_token_ids() const noexcept {
        return default_stop_token_ids_;
    }

    [[nodiscard]] std::size_t vocab_size() const noexcept { return decoded_token_bytes_.size(); }

    [[nodiscard]] bool is_special_token(int id) const noexcept;
    [[nodiscard]] bool is_valid_token(int id) const noexcept;
    // Whether the ids are exactly 0 to size - 1.
    [[nodiscard]] bool has_exact_token_domain(std::size_t size) const noexcept;

private:
    bool append_ordinary(std::vector<int>& ids, std::string_view text,
                         std::size_t max_tokens) const;

    std::vector<std::string> decoded_token_bytes_;
    std::vector<bool> valid_token_ids_;
    std::vector<bool> special_token_ids_;
    // Vocabulary entries by their raw bytes (ignore_merges lookup of a whole word).
    std::unordered_map<std::string, int> bytes_to_id_;
    BpeMergeTable bpe_merge_rules_;
    std::array<int, 256> byte_token_ids_{};
    std::vector<AddedToken> added_tokens_;
    std::array<std::vector<std::size_t>, 256> added_token_candidates_;
    std::vector<int> default_stop_token_ids_;
    std::string bos_token_;
    int bos_token_id_ = -1;
};

} // namespace ninfer::text
