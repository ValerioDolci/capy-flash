#pragma once

#include "models/glimmer/frontend/tokenizer.h"

#include <ninfer/types.h>

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::models::glimmer::frontend {

// Token frontiers of a rendered chat prompt where a shorter conversation's prompt ends, i.e. the
// prefixes reusable across turns. The template renders <|begin_of_text|>, one system block
// "<|start|>system<|message|>...<|eot|>" (identity, dates, the leading system message, tools,
// effort, recipients), then each further message as one or more
// "<|start|>ROLE[ to=RECIPIENT]<|message|>body" closed by <|eom|> or <|eot|>, and the generation
// prompt "<|start|>assistant". Client text is escaped by the template ("<|" becomes "< |") and
// encoded literally, so these control tokens appear only as block delimiters.
struct PromptLayout {
    // End of the system block: the shared preamble of identity, tools, effort and the leading
    // system message.
    std::uint32_t leading_frontier = 0;
    // Index n: the end of the n-th message's last block, where the prompt of the first n messages
    // places its generation prompt; absent where that prompt differs before it: n = 0 when a
    // leading system message is folded into the system block, and after an assistant message with
    // tool calls followed by another assistant message (its last call ends with <|eom|> there and
    // with <|eot|> in the shorter prompt).
    std::vector<std::optional<std::uint32_t>> message_frontiers;
};

struct LayoutTokens {
    int begin_of_text = -1;
    int start         = -1;
    int eom           = -1;
    int eot           = -1;
    // The generation prompt "<|start|>assistant".
    std::vector<int> generation_prompt;
};

[[nodiscard]] LayoutTokens layout_tokens(const Tokenizer& tokenizer);

// Throws std::logic_error when the ids do not have the block structure of `messages`.
[[nodiscard]] PromptLayout inspect_prompt_layout(std::span<const int> ids,
                                                 std::span<const ChatMessage> messages,
                                                 const LayoutTokens& tokens);

} // namespace ninfer::models::glimmer::frontend
