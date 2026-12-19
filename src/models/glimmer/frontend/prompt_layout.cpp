#include "models/glimmer/frontend/prompt_layout.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::models::glimmer::frontend {
namespace {

bool instruction(ChatRole role) { return role == ChatRole::System || role == ChatRole::Developer; }

int require(const Tokenizer& tokenizer, std::string_view content) {
    const auto id = tokenizer.added_token_id(content);
    if (!id) { throw std::invalid_argument("tokenizer lacks " + std::string(content)); }
    return *id;
}

// The blocks the template renders for a message after the system block.
std::size_t blocks_of(const ChatMessage& message) {
    if (message.role != ChatRole::Assistant) { return 1; }
    const bool body      = std::any_of(message.parts.begin(), message.parts.end(),
                                       [](const MessagePart& part) { return !part.text.empty(); });
    const bool reasoning = !message.reasoning_content.empty();
    std::size_t blocks   = reasoning ? 1 : 0;
    if (!message.tool_calls.empty()) {
        blocks += (body ? 1 : 0) + message.tool_calls.size();
    } else if (body || !reasoning) {
        ++blocks;
    }
    return blocks;
}

} // namespace

LayoutTokens layout_tokens(const Tokenizer& tokenizer) {
    return LayoutTokens{.begin_of_text     = tokenizer.bos_token_id(),
                        .start             = require(tokenizer, "<|start|>"),
                        .eom               = require(tokenizer, "<|eom|>"),
                        .eot               = require(tokenizer, "<|eot|>"),
                        .generation_prompt = tokenizer.encode("<|start|>assistant")};
}

PromptLayout inspect_prompt_layout(std::span<const int> ids, std::span<const ChatMessage> messages,
                                   const LayoutTokens& tokens) {
    const auto malformed = [](const char* what) {
        throw std::logic_error(std::string("prompt tokens lack the block structure of the chat "
                                           "template: ") +
                               what);
    };
    std::size_t pos = 0;
    // One block: <|start|> at pos, through the next <|eom|> or <|eot|>.
    const auto block = [&] {
        if (pos >= ids.size() || ids[pos] != tokens.start) { malformed("a block does not open"); }
        for (std::size_t i = pos + 1; i < ids.size(); ++i) {
            if (ids[i] == tokens.eom || ids[i] == tokens.eot) {
                pos = i + 1;
                return;
            }
        }
        malformed("a block does not close");
    };
    const auto frontier = [](std::size_t value) { return static_cast<std::uint32_t>(value); };

    if (ids.empty() || ids[0] != tokens.begin_of_text) { malformed("no leading bos"); }
    pos = 1;
    block();
    PromptLayout layout;
    layout.leading_frontier = frontier(pos);
    layout.message_frontiers.assign(messages.size() + 1, std::nullopt);
    const std::size_t first = !messages.empty() && instruction(messages[0].role) ? 1 : 0;
    if (first == 0) { layout.message_frontiers[0] = frontier(pos); }
    for (std::size_t index = first; index < messages.size(); ++index) {
        for (std::size_t count = blocks_of(messages[index]); count != 0; --count) { block(); }
        const bool reopened = messages[index].role == ChatRole::Assistant &&
                              !messages[index].tool_calls.empty() && index + 1 < messages.size() &&
                              messages[index + 1].role == ChatRole::Assistant;
        if (!reopened) { layout.message_frontiers[index + 1] = frontier(pos); }
    }
    if (first == 1) { layout.message_frontiers[1] = layout.leading_frontier; }
    if (!std::equal(ids.begin() + static_cast<std::ptrdiff_t>(pos), ids.end(),
                    tokens.generation_prompt.begin(), tokens.generation_prompt.end())) {
        malformed("the generation prompt does not follow the last message");
    }
    return layout;
}

} // namespace ninfer::models::glimmer::frontend
