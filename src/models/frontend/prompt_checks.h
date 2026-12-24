#pragma once

// The checks every family's frontend makes on a prompt's tokens and on a request's stop policy.

#include "ninfer/types.h"
#include "text/unicode.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>

namespace ninfer::models {

[[noreturn]] inline void throw_context_length_exceeded(std::size_t prompt_tokens,
                                                       std::uint32_t max_context,
                                                       bool at_least = false) {
    throw RequestError(RequestErrorKind::ContextLengthExceeded,
                       context_length_message(prompt_tokens, max_context, at_least));
}

[[nodiscard]] inline std::uint32_t checked_token_count(std::size_t count) {
    if (count > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("prompt token count exceeds uint32_t");
    }
    return static_cast<std::uint32_t>(count);
}

// `what` ("prompt", "continuation") names the tokens in the refusal.
template <class Tokenizer>
void check_vocabulary(const Tokenizer& tokenizer, std::span<const TokenId> tokens,
                      const char* what) {
    for (const TokenId token : tokens) {
        if (!tokenizer.is_valid_token(token)) {
            throw std::out_of_range(
                std::string(what) +
                " token is outside the checkpoint vocabulary: " + std::to_string(token));
        }
    }
}

// The caller's policy with the model's stop tokens in it (StopPolicy::include_model_defaults),
// each token and string once.
template <class Tokenizer>
[[nodiscard]] StopPolicy merge_stop_policy(const Tokenizer& tokenizer, const StopPolicy& caller) {
    StopPolicy result;
    result.publish_stop_token = caller.publish_stop_token;
    const auto append_token   = [&](TokenId token) {
        if (!tokenizer.is_valid_token(token)) {
            throw std::invalid_argument("stop token id is outside the checkpoint vocabulary: " +
                                          std::to_string(token));
        }
        if (std::ranges::find(result.token_ids, token) == result.token_ids.end()) {
            result.token_ids.push_back(token);
        }
    };
    if (caller.include_model_defaults) {
        for (const int token : tokenizer.default_stop_token_ids()) { append_token(token); }
    }
    for (const TokenId token : caller.token_ids) { append_token(token); }
    for (const StopString& stop : caller.strings) {
        if (stop.text.empty()) { throw std::invalid_argument("stop string must not be empty"); }
        (void)text::unicode_internal::utf8_codepoints(stop.text, "stop string");
        const bool duplicate = std::ranges::any_of(result.strings, [&](const StopString& known) {
            return known.text == stop.text && known.channel == stop.channel &&
                   known.include_in_output == stop.include_in_output;
        });
        if (!duplicate) { result.strings.push_back(stop); }
    }
    return result;
}

} // namespace ninfer::models
