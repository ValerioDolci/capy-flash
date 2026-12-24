#include "models/inkling2/frontend/turn.h"

#include "models/frontend/output_session_impl.h"

namespace ninfer::models::inkling2::frontend {

bool Turn::push(TokenId token) {
    const bool was_reasoning = parser_.in_reasoning();
    OutputStep step          = parser_.push(token);
    extend_deltas(deltas_, std::move(step.deltas));
    if ((was_reasoning || parser_.in_body()) && !parser_.in_reasoning()) { thinking_ = false; }
    return step.stop;
}

OutputTerminal Turn::finish(ToolCallRegionEnd end) {
    OutputTerminal terminal = parser_.finish(end);
    extend_deltas(deltas_, std::move(terminal.deltas));
    terminal.deltas = take_deltas();
    return terminal;
}

} // namespace ninfer::models::inkling2::frontend

template class ninfer::models::OutputSession<ninfer::models::inkling2::frontend::Turn>;
