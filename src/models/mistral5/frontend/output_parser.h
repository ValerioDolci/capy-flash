#pragma once

#include "models/mistral5/frontend/tokenizer.h"

#include <ninfer/types.h>

#include <cstdint>
#include <string>
#include <vector>

namespace ninfer::models::mistral5::frontend {

// How the generated text ended. A tool call still open at ModelStop (the model's </s> ends its
// arguments) is completed when they parse; one open at Cut (token budget, context limit, stop
// string, cancellation) stays ordinary content.
enum class ToolCallRegionEnd : std::uint8_t {
    ModelStop,
    Cut,
};

struct OutputStep {
    std::vector<OutputDelta> deltas;
    // The token ends the turn: </s>, or a control token that opens a turn the model does not
    // write (<s>, [INST], [TOOL_RESULTS], [SYSTEM_PROMPT], [AVAILABLE_TOOLS], [MODEL_SETTINGS]).
    bool stop = false;
};

struct OutputTerminal {
    std::vector<OutputDelta> deltas;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics diagnostics;
};

// Channels of one generated Mistral 5 turn, token by token, as the official parser reads them
// (vLLM's MistralParser over mistral_common's v15 format):
//   [THINK]reasoning[/THINK]content
//   ([TOOL_CALLS]name[ARGS]arguments)*   ended by the next [TOOL_CALLS] or by </s>
// [THINK] opens reasoning from content (again inside reasoning: ignored); [/THINK] closes it (in
// content: ignored); [TOOL_CALLS] ends reasoning or content and opens a call. A name followed by
// "{" without [ARGS] starts the arguments at that brace; [CALL_ID] text is skipped. The name is
// stripped of whitespace; the arguments are the first JSON value of their stripped text ("{}"
// when empty), the text after it dropped. Reasoning loses its trailing whitespace, and content
// made only of whitespace is dropped when the turn calls tools. Reasoning and content are
// published as soon as they form complete UTF-8 (whitespace that may yet be dropped is held); a
// call is completed when it closes and becomes ordinary content (name and arguments text) when its
// arguments are not a JSON object, its name is empty or outside [A-Za-z0-9_-], or it names a tool
// filtered out for the turn. The parser is a value: copy it to preview tokens and keep or drop the
// copy.
class OutputParser {
public:
    explicit OutputParser(const Tokenizer& tokenizer,
                          std::vector<std::string> filtered_out_tool_names = {});

    [[nodiscard]] OutputStep push(int token);
    [[nodiscard]] OutputTerminal finish(ToolCallRegionEnd end);

    [[nodiscard]] bool stopped() const noexcept { return stopped_; }

    // Inside [THINK]: the next model token is reasoning (or the token that closes it).
    [[nodiscard]] bool in_reasoning() const noexcept { return state_ == State::Reasoning; }

    // Inside a tool call (its name, id or arguments).
    [[nodiscard]] bool in_tool_call() const noexcept {
        return state_ == State::ToolName || state_ == State::ToolCallId ||
               state_ == State::ToolArgs;
    }

    // Tokens of reasoning bodies (their delimiters excluded).
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept { return reasoning_tokens_; }

    // Calls completed so far.
    [[nodiscard]] const std::vector<GeneratedToolCall>& tool_calls() const noexcept {
        return tool_calls_;
    }

private:
    enum class State : std::uint8_t { Content, Reasoning, ToolName, ToolCallId, ToolArgs };

    struct Ids {
        int bos          = -1;
        int eos          = -1;
        int think        = -1;
        int think_end    = -1;
        int tool_calls   = -1;
        int args         = -1;
        int call_id      = -1;
        int inst         = -1;
        int tool_results = -1;
        int system       = -1;
        int tools        = -1;
        int settings     = -1;
    };

    void flush_text(std::vector<OutputDelta>& deltas);
    void content_text(std::vector<OutputDelta>& deltas, std::string text);
    void reasoning_text(std::vector<OutputDelta>& deltas, std::string text);
    void open_call(std::vector<OutputDelta>& deltas);
    void close_call(std::vector<OutputDelta>& deltas, ToolCallRegionEnd end);
    static void append(std::vector<OutputDelta>& deltas, OutputChannel channel, std::string text);

    const Tokenizer* tokenizer_;
    Ids ids_;
    std::vector<std::string> filtered_out_tool_names_;
    State state_ = State::Content;
    TokenStreamDecoder text_;
    // Content made only of whitespace so far: dropped if the turn calls a tool.
    std::string held_space_;
    bool content_seen_ = false;
    // Trailing whitespace of the reasoning: published only if more reasoning follows.
    std::string reasoning_space_;
    // The open call's raw name and argument bytes.
    std::string name_;
    std::string arguments_;
    std::vector<GeneratedToolCall> tool_calls_;
    ToolCallParseDiagnostics diagnostics_;
    std::uint32_t reasoning_tokens_ = 0;
    bool stopped_                   = false;
    bool finished_                  = false;
};

} // namespace ninfer::models::mistral5::frontend
