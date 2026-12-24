#pragma once

// Token ids back to text, for every tokenizer whose tokens are byte strings.

#include <algorithm>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::text {

struct DecodedTokenView {
    std::string_view bytes;
    bool special = false;
};

struct DecodeOptions {
    bool skip_special_tokens = false;
    // A last id among these is left out of the text.
    std::vector<int> stop_token_ids;
};

// The bytes of `ids` in a row, which need not be complete UTF-8. `tokenizer.decode_token_bytes`
// gives those of one id.
template <class Tokenizer>
[[nodiscard]] std::string decoded_bytes(const Tokenizer& tokenizer, std::span<const int> ids,
                                        const DecodeOptions& options) {
    if (!ids.empty() &&
        std::ranges::find(options.stop_token_ids, ids.back()) != options.stop_token_ids.end()) {
        ids = ids.first(ids.size() - 1);
    }
    std::string bytes;
    for (const int id : ids) {
        bytes += tokenizer.decode_token_bytes(id, options.skip_special_tokens);
    }
    return bytes;
}

} // namespace ninfer::text
