#pragma once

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

namespace ninfer::models::mistral5::frontend {

struct EncodeOptions {
    // Recognizes the spelling of a control token ("[INST]", "</s>") as that token. mistral_common
    // never does (client text spelling one stays text), so the chat template leaves it off.
    bool parse_special_tokens = false;
    std::size_t max_tokens    = std::numeric_limits<std::size_t>::max();
};

struct DecodeOptions {
    bool skip_special_tokens = false;
    std::vector<int> stop_token_ids;
};

struct DecodedTokenView {
    std::string_view bytes;
    bool special = false;
};

// The reasoning_effort field of tekken.json's model_settings_builder: the efforts the checkpoint
// accepts and the one a request without an effort gets.
struct ReasoningEffortSettings {
    std::vector<std::string> values;
    std::optional<std::string> default_value;
    bool accepts_none = false;
};

// The tekken tokenizer of tekken.json, as mistral_common's Tekkenizer runs it through tiktoken:
// ids 0..num_special-1 are the control tokens (special_tokens, then <SPECIAL_n> fillers), id
// num_special + r is the vocabulary entry of rank r (the vocabulary cut to default_vocab_size). The
// text is split by the tekken expression (the o200k one without contractions, digits grouped by
// three from the right); a piece found in the vocabulary is one token, otherwise its bytes merge
// pairwise, the lowest-ranked concatenation first and the leftmost on equal rank.
class Tokenizer {
public:
    explicit Tokenizer(std::string_view tekken_json);
    // The rank index views the token bytes: copies would dangle.
    Tokenizer(const Tokenizer&)                = delete;
    Tokenizer& operator=(const Tokenizer&)     = delete;
    Tokenizer(Tokenizer&&) noexcept            = default;
    Tokenizer& operator=(Tokenizer&&) noexcept = default;
    ~Tokenizer()                               = default;

    [[nodiscard]] std::vector<int> encode(std::string_view text, EncodeOptions options = {}) const;
    // Appends the ordinary-text tokens of `text` to `ids`; false once `ids` holds max_tokens.
    bool append(std::vector<int>& ids, std::string_view text,
                std::size_t max_tokens = std::numeric_limits<std::size_t>::max()) const;
    [[nodiscard]] std::string decode(std::span<const int> ids, DecodeOptions options = {}) const;
    [[nodiscard]] DecodedTokenView decoded_token(int id) const;
    [[nodiscard]] std::string_view decode_token_bytes(int id,
                                                      bool skip_special_tokens = false) const;

    // Id of a control token by its exact spelling.
    [[nodiscard]] std::optional<int> special_token_id(std::string_view content) const;
    [[nodiscard]] int require_special_token(std::string_view content) const;

    [[nodiscard]] int bos_id() const noexcept { return bos_id_; }

    [[nodiscard]] int eos_id() const noexcept { return eos_id_; }

    [[nodiscard]] const std::vector<int>& default_stop_token_ids() const noexcept {
        return default_stop_token_ids_;
    }

    [[nodiscard]] std::size_t vocab_size() const noexcept { return decoded_token_bytes_.size(); }

    [[nodiscard]] std::size_t num_special_tokens() const noexcept { return num_special_; }

    [[nodiscard]] const std::string& version() const noexcept { return version_; }

    [[nodiscard]] const ReasoningEffortSettings& reasoning_effort() const noexcept {
        return reasoning_effort_;
    }

    [[nodiscard]] bool is_special_token(int id) const noexcept;
    [[nodiscard]] bool is_valid_token(int id) const noexcept;
    [[nodiscard]] bool has_exact_token_domain(std::size_t size) const noexcept;

private:
    bool append_ordinary(std::vector<int>& ids, std::string_view text,
                         std::size_t max_tokens) const;
    [[nodiscard]] int rank_of(std::string_view bytes) const;
    void append_piece(std::vector<int>& out, std::string_view piece) const;

    std::size_t num_special_ = 0;
    std::string version_;
    // Bytes of every id (control tokens: their spelling).
    std::vector<std::string> decoded_token_bytes_;
    // Vocabulary entries by their bytes: the rank (id - num_special).
    std::unordered_map<std::string_view, int> ranks_;
    std::array<std::vector<int>, 256> special_candidates_;
    int bos_id_ = -1;
    int eos_id_ = -1;
    std::vector<int> default_stop_token_ids_;
    ReasoningEffortSettings reasoning_effort_;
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

} // namespace ninfer::models::mistral5::frontend
