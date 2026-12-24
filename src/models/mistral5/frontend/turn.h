#pragma once

#include "models/frontend/output_session.h"
#include "models/mistral5/frontend/output_parser.h"

#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::mistral5::frontend {

// One generated Mistral 5 turn as the output session reads it (models/frontend/output_session.h).
// The model opens its reasoning itself with [THINK]: the tokens inside it, the closing one
// included, are its thinking.
class Turn {
public:
    using Tokenizer                           = frontend::Tokenizer;
    static constexpr bool kPublishesEachToken = true;

    Turn(const Tokenizer& tokenizer, std::vector<std::string> filtered_out_tool_names)
        : parser_(tokenizer, std::move(filtered_out_tool_names)) {}

    bool push(TokenId token);

    [[nodiscard]] std::vector<OutputDelta> take_deltas() { return std::exchange(deltas_, {}); }

    [[nodiscard]] OutputTerminal finish(ToolCallRegionEnd end);

    [[nodiscard]] bool thinking() const noexcept { return parser_.in_reasoning(); }

    [[nodiscard]] bool in_reasoning() const noexcept { return parser_.in_reasoning(); }

private:
    OutputParser parser_;
    std::vector<OutputDelta> deltas_;
};

} // namespace ninfer::models::mistral5::frontend
