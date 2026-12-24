#include "models/mistral5/frontend/turn.h"

#include "models/frontend/output_session_impl.h"

namespace ninfer::models::mistral5::frontend {

bool Turn::push(TokenId token) {
    OutputStep step = parser_.push(token);
    extend_deltas(deltas_, std::move(step.deltas));
    return step.stop;
}

OutputTerminal Turn::finish(ToolCallRegionEnd end) {
    OutputTerminal terminal = parser_.finish(end);
    extend_deltas(deltas_, std::move(terminal.deltas));
    terminal.deltas = take_deltas();
    return terminal;
}

} // namespace ninfer::models::mistral5::frontend

template class ninfer::models::OutputSession<ninfer::models::mistral5::frontend::Turn>;
