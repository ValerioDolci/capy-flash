#pragma once

#include "models/mistral5/frontend/tokenizer.h"
#include "models/vision/prompt_media.h"

#include <ninfer/types.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::mistral5::frontend {

// The effort written in [MODEL_SETTINGS]: PromptOptions::reasoning_effort, else a
// "reasoning_effort" string in chat_template_kwargs_json, else the lowest accepted effort when
// enable_thinking is false, else the builder's default. A requested effort the checkpoint does not
// accept takes the nearest accepted one on none < minimal < low < medium < high < xhigh < max (the
// higher on a tie): with low, high and max, none and minimal give low, medium gives high, xhigh
// gives max. nullopt (no settings block) without a reasoning_effort builder, or with a builder
// that has no default when nothing is requested.
[[nodiscard]] std::optional<std::string>
resolve_reasoning_effort(const ReasoningEffortSettings& settings, const PromptOptions& options);

struct ChatEncodeOptions {
    PromptContinuationMode continuation = PromptContinuationMode::NewAssistantTurn;
    std::optional<std::string> reasoning_effort;
    std::span<const std::string> tool_jsons;
    // Encoding stops once the ids reach this count (EncodedChat::truncated).
    std::size_t max_tokens = std::numeric_limits<std::size_t>::max();
    // The token grid (columns, rows of merged tokens) of every media part, in message and part
    // order; empty when the messages have none.
    std::span<const std::pair<std::uint32_t, std::uint32_t>> images;
};

struct EncodedChat {
    std::vector<int> ids;
    bool truncated = false;
    // Index n: the token frontier after the first n input messages; nullopt inside consecutive
    // messages of one role that the format merges, and inside a group of tool results it reorders.
    std::vector<std::optional<std::uint32_t>> message_boundaries;
    // The frontier after [/AVAILABLE_TOOLS] when the request declares tools and has a user turn.
    std::optional<std::uint32_t> tools_end;
    // The frontier where each assistant message starts, in order (the end of the message before
    // it: the format writes no header).
    std::vector<std::uint32_t> assistant_begins;
    // Per media part (ChatEncodeOptions::images order): its [IMG] rows, one span per token row.
    std::vector<std::vector<vision::TokenSpan>> image_spans;
};

// The mode a conversation is encoded with: a final assistant message without tool calls is
// continued even when the client did not ask, since the format has no other way to answer after it
// (agentic clients send one, e.g. to ask for a closing summary).
[[nodiscard]] PromptContinuationMode resolve_continuation(std::span<const ChatMessage> messages,
                                                          PromptContinuationMode requested);

// The chat format v15 of mistral_common (the V15 request normalizer, then InstructTokenizerV15),
// built as ids: control tokens between the tekken encodings of the texts, so client text that
// spells a control token stays text.
//
//   <s> per message, in order:
//     system:    [SYSTEM_PROMPT]text[/SYSTEM_PROMPT]
//     user:      ([AVAILABLE_TOOLS]tools[/AVAILABLE_TOOLS] [MODEL_SETTINGS]{"reasoning_effort":
//                "e"}[/MODEL_SETTINGS], before the first user message only)[INST]content[/INST]
//
// A user content is text and image chunks: text runs coalesce as below, an image ends the run
// and stays a chunk; when the content is text chunks followed by one image, the image goes first
// (mistral_common's _maybe_put_image_first). An image is its rows of [IMG] tokens, each row ended
// by [IMG_BREAK], the last by [IMG_END].
//     assistant: ([THINK]reasoning[/THINK])text([TOOL_CALLS]name[ARGS]arguments)*</s>
//     tool:      [TOOL_RESULTS]text[/TOOL_RESULTS]
//
// Normalization: Developer messages are system messages; the text parts of a message join with
// no separator; consecutive user messages (and consecutive assistant messages) merge, their
// non-empty texts joined by "\n\n"; consecutive tool results are ordered by their call's position
// in the preceding assistant calls. An assistant text without reasoning loses its trailing spaces.
// Tools are json.dumps of [{"type": "function", "function": {"name", "description" (default ""),
// "parameters" (default {})}}]; call arguments are json.dumps of their JSON value ("{}" when
// empty, a JSON string when they do not parse). ContinueFinalAssistant leaves the final assistant
// message open (no </s>). Rejected (std::invalid_argument): media outside user messages, an
// assistant message with no text, reasoning or calls, a final assistant message of a new turn, a
// continuation whose final message is not the assistant's, and tool definitions that are not
// function objects.
[[nodiscard]] EncodedChat encode_chat(const Tokenizer& tokenizer,
                                      std::span<const ChatMessage> messages,
                                      const ChatEncodeOptions& options);

} // namespace ninfer::models::mistral5::frontend
