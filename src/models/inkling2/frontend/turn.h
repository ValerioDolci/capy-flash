#pragma once

#include "models/frontend/output_session.h"
#include "models/inkling2/frontend/output_parser.h"

#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::inkling2::frontend {

// One generated Inkling 2 turn as the output session reads it (models/frontend/output_session.h).
// The thinking phase of a chat prompt is open from the first generated token: the model always
// begins its turn with <|message_model|><|content_thinking|>. The <|end_message|> of that message
// closes it, or the opening of a message that is not thinking.
class Turn {
public:
    using Tokenizer                           = frontend::Tokenizer;
    static constexpr bool kPublishesEachToken = true;

    Turn(const Tokenizer& tokenizer, std::vector<std::string> filtered_out_tool_names,
         bool opens_thinking)
        : parser_(tokenizer, std::move(filtered_out_tool_names)), thinking_(opens_thinking) {}

    bool push(TokenId token);

    [[nodiscard]] std::vector<OutputDelta> take_deltas() { return std::exchange(deltas_, {}); }

    [[nodiscard]] OutputTerminal finish(ToolCallRegionEnd end);

    [[nodiscard]] bool thinking() const noexcept { return thinking_; }

    [[nodiscard]] bool in_reasoning() const noexcept { return parser_.in_reasoning(); }

private:
    OutputParser parser_;
    std::vector<OutputDelta> deltas_;
    bool thinking_ = false;
};

} // namespace ninfer::models::inkling2::frontend
