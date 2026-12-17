#pragma once

// Turn anchors (--turn-anchors N). A same-session follow-up consumes the previous turn's
// continuation and its own turn-closure capture replaces the previous closure, so once turn N+1 is
// running no checkpoint is left at the end of turn N, and a cancelled or edited turn would
// re-prefill the whole conversation. A private long-anchor opportunity at the message boundary
// before the final message (and, with N > 1, before the messages preceding it) makes the
// follow-up's prefill capture a checkpoint at that branch point, where a request that edits or
// replaces the final message resumes. On a model whose prefill splits at its execution frontiers
// the anchor moves to the header of the last reply before it, where the turn before closed, and
// only a prefill that starts before that header captures it: a client that replaces the messages
// after the last reply on every request resumes there, while a conversation that only appends
// resumes at or past it, captures nothing, and re-prefills an edited final message as without the
// anchor. The Engine keeps and replaces an anchor like an explicit one, within
// --max-long-anchors-per-continuation. Protocol markers stay first:
// Engine order follows the marker order, and the anchors are the first to go when the protocol
// markers already fill the explicit-marker budget: a client that sends
// kMaximumExplicitPromptCacheMarkers breakpoints (Anthropic allows exactly that many) must not be
// rejected because the serving layer appended its own anchor on top.

#include "ninfer/types.h"

#include <cstdint>

namespace ninfer::serve {

void add_turn_anchor_markers(ninfer::PromptInput& input, std::uint32_t turn_anchors);

} // namespace ninfer::serve
