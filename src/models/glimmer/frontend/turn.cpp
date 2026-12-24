#include "models/glimmer/frontend/turn.h"

#include "models/frontend/output_session_impl.h"

namespace ninfer::models::glimmer::frontend {

ConstrainedTurn::ConstrainedTurn(const Tokenizer& tokenizer, bool in_answer)
    : tokenizer_(&tokenizer), message_(tokenizer.added_token_id("<|message|>").value()),
      eom_(tokenizer.added_token_id("<|eom|>").value()) {
    if (in_answer) { body_ = OutputChannel::Content; }
}

void ConstrainedTurn::push(TokenId token) {
    const text::DecodedTokenView decoded = tokenizer_->decoded_token(token);
    if (token == message_) {
        body_ = header_.ends_with("=self") ? OutputChannel::Reasoning : OutputChannel::Content;
    } else if (token == eom_) {
        close();
    } else if (!decoded.special && body_) {
        append_delta(deltas_, *body_, text_.push(decoded.bytes));
    } else if (!decoded.special) {
        header_.append(decoded.bytes);
    }
}

void ConstrainedTurn::close() {
    if (body_) { append_delta(deltas_, *body_, text_.finish()); }
    body_.reset();
    header_.clear();
}

Turn::Turn(const Tokenizer& tokenizer, std::vector<std::string> tool_names,
           std::vector<std::string> filtered_out_tool_names, bool opens_thinking, bool constrained)
    : tokenizer_(&tokenizer), parser_(std::move(tool_names), std::move(filtered_out_tool_names)),
      thinking_(opens_thinking) {
    if (constrained) { constrained_.emplace(tokenizer, !opens_thinking); }
}

bool Turn::push(TokenId token) {
    const bool was_reasoning = in_reasoning();
    if (constrained_) {
        constrained_->push(token);
    } else {
        parser_.push(text_.push(tokenizer_->decode_token_bytes(token)));
    }
    if ((was_reasoning || in_body()) && !in_reasoning()) { thinking_ = false; }
    return false;
}

std::vector<OutputDelta> Turn::take_deltas() {
    return constrained_ ? constrained_->emit() : parser_.emit();
}

OutputTerminal Turn::finish(ToolCallRegionEnd /*end*/) {
    if (constrained_) { constrained_->close(); }
    parser_.push(text_.finish());
    std::vector<OutputDelta> deltas = take_deltas();
    OutputTerminal terminal         = parser_.finish();
    extend_deltas(deltas, std::move(terminal.deltas));
    terminal.deltas = std::move(deltas);
    return terminal;
}

} // namespace ninfer::models::glimmer::frontend

template class ninfer::models::OutputSession<ninfer::models::glimmer::frontend::Turn>;
