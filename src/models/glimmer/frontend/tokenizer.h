#pragma once

#include "text/bpe.h"
#include "text/byte_span.h"
#include "text/utf8_stream.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ninfer::models::glimmer::frontend {

struct EncodeOptions {
    bool parse_added_tokens = true;
    std::size_t max_tokens  = std::numeric_limits<std::size_t>::max();
};

struct DecodeOptions {
    bool skip_special_tokens = false;
    std::vector<int> stop_token_ids;
};

struct AddedToken {
    int id = -1;
    std::string content;
    bool single_word = false;
    bool lstrip      = false;
    bool rstrip      = false;
    bool normalized  = false;
    bool special     = false;
};

struct DecodedTokenView {
    std::string_view bytes;
    bool special = false;
};

struct TokenizerResources {
    std::string_view tokenizer_json;
    std::string_view tokenizer_config_json;
    std::string_view generation_config_json;
};

// Muse Glimmer tokenizer: byte-level BPE over the o200k pre-tokenization, no normalizer, whole
// pre-tokenized words found in the vocabulary emitted directly (ignore_merges), special tokens
// split out before pre-tokenization (leftmost-longest). The checkpoint's TemplateProcessing
// post-processor prepends <|begin_of_text|> to an encoding with added special tokens; encode never
// adds it (the chat template writes the bos itself), as Hugging Face with
// add_special_tokens=False.
class Tokenizer {
public:
    explicit Tokenizer(TokenizerResources resources);

    // Literal spans suppress added-token recognition: their bytes are encoded as ordinary text
    // together with the ordinary text around them.
    std::vector<int> encode(std::string_view text, EncodeOptions options = {},
                            std::span<const text::ByteSpan> literal_spans = {}) const;
    std::string decode(std::span<const int> ids, DecodeOptions options = {}) const;
    [[nodiscard]] DecodedTokenView decoded_token(int id) const;
    [[nodiscard]] std::string_view decode_token_bytes(int id,
                                                      bool skip_special_tokens = false) const;
    // Id of an added token by its exact content.
    [[nodiscard]] std::optional<int> added_token_id(std::string_view content) const;

    // tokenizer_config.json bos_token, the special token the post-processor prepends.
    [[nodiscard]] const std::string& bos_token() const noexcept { return bos_token_; }

    [[nodiscard]] int bos_token_id() const noexcept { return bos_token_id_; }

    [[nodiscard]] const std::vector<int>& default_stop_token_ids() const noexcept {
        return default_stop_token_ids_;
    }

    [[nodiscard]] std::size_t vocab_size() const noexcept { return decoded_token_bytes_.size(); }

    [[nodiscard]] bool is_special_token(int id) const noexcept;
    [[nodiscard]] bool is_valid_token(int id) const noexcept;
    [[nodiscard]] bool has_exact_token_domain(std::size_t size) const noexcept;

private:
    bool append_ordinary(std::vector<int>& ids, std::string_view text,
                         std::size_t max_tokens) const;

    std::vector<std::string> decoded_token_bytes_;
    std::vector<bool> valid_token_ids_;
    std::vector<bool> special_token_ids_;
    // Vocabulary entries by their raw bytes (ignore_merges lookup of a whole word).
    std::unordered_map<std::string, int> bytes_to_id_;
    text::BpeMergeTable bpe_merge_rules_;
    std::array<int, 256> byte_token_ids_{};
    std::vector<AddedToken> added_tokens_;
    std::array<std::vector<std::size_t>, 256> added_token_candidates_;
    std::vector<int> default_stop_token_ids_;
    std::string bos_token_;
    int bos_token_id_ = -1;
};

// Streaming detokenization: token bytes are appended as they are generated and only complete
// UTF-8 sequences are returned. A sequence split across tokens is held until its last byte
// arrives; a malformed sequence becomes U+FFFD (one per maximal subpart), as does an incomplete
// one at finish().
class TokenStreamDecoder {
public:
    explicit TokenStreamDecoder(const Tokenizer& tokenizer) : tokenizer_(&tokenizer) {}

    [[nodiscard]] std::string push(int id, bool skip_special_tokens = false);
    [[nodiscard]] std::string push_bytes(std::string_view bytes);
    [[nodiscard]] std::string finish();

    [[nodiscard]] bool pending() const noexcept { return utf8_.pending(); }

private:
    const Tokenizer* tokenizer_;
    text::Utf8Stream utf8_;
};

} // namespace ninfer::models::glimmer::frontend
