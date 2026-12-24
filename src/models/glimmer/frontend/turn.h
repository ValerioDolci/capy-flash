#pragma once

#include "models/frontend/output_session.h"
#include "models/glimmer/frontend/output_parser.h"
#include "models/glimmer/frontend/tokenizer.h"
#include "text/utf8_stream.h"

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::glimmer::frontend {

// The channels of a constrained turn, token by token. Its grammar admits only the template's
// messages to=self and to=user, so the control tokens alone delimit them, and text that spells a
// marker stays text, which OutputParser would read as structure.
class ConstrainedTurn {
public:
    // `in_answer`: a token prompt, whose output is the constrained content alone.
    ConstrainedTurn(const Tokenizer& tokenizer, bool in_answer);

    void push(TokenId token);

    // What the tokens since the last call published.
    [[nodiscard]] std::vector<OutputDelta> emit() { return std::exchange(deltas_, {}); }

    // Ends the open message, whose last character may be incomplete.
    void close();

    [[nodiscard]] std::optional<OutputChannel> body() const noexcept { return body_; }

private:
    const Tokenizer* tokenizer_;
    TokenId message_;
    TokenId eom_;
    text::Utf8Stream text_;
    std::string header_;
    std::optional<OutputChannel> body_; // the open message
    std::vector<OutputDelta> deltas_;
};

// One generated Muse Glimmer turn as the output session reads it (models/frontend/
// output_session.h). The text of an Engine step is published once, where the step ends, as vLLM
// publishes one delta per step. The thinking phase of a chat prompt is open from the first
// generated token: the prompt ends with "<|start|>assistant" and the model writes its reasoning
// message " to=self<|message|>..." first. The <|eom|> of that message closes it, or the opening of
// a message to another recipient. The turn ends at the policy's stop tokens only.
class Turn {
public:
    using Tokenizer                           = frontend::Tokenizer;
    static constexpr bool kPublishesEachToken = false;

    // `constrained`: a grammar constrains the turn, which without a thinking phase (a token prompt)
    // is the answer's content alone.
    Turn(const Tokenizer& tokenizer, std::vector<std::string> tool_names,
         std::vector<std::string> filtered_out_tool_names, bool opens_thinking, bool constrained);

    bool push(TokenId token);
    [[nodiscard]] std::vector<OutputDelta> take_deltas();
    [[nodiscard]] OutputTerminal finish(ToolCallRegionEnd end);

    [[nodiscard]] bool thinking() const noexcept { return thinking_; }

    [[nodiscard]] bool in_reasoning() const noexcept {
        return constrained_ ? constrained_->body() == OutputChannel::Reasoning
                            : parser_.in_reasoning();
    }

private:
    // Inside a message of any recipient.
    [[nodiscard]] bool in_body() const noexcept {
        return constrained_ ? constrained_->body().has_value() : parser_.in_body();
    }

    const Tokenizer* tokenizer_;
    OutputParser parser_;
    // Reads the turn in the parser's place when a grammar constrains it.
    std::optional<ConstrainedTurn> constrained_;
    // The turn's text for the parser, special tokens spelled out, in complete UTF-8.
    text::Utf8Stream text_;
    bool thinking_ = false;
};

} // namespace ninfer::models::glimmer::frontend
