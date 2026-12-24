#pragma once

// The attention envelopes of a round's graph: the frontiers and columns every attention of the
// round may read.

#include "models/mistral5/program/context.h"

#include <cstdint>

namespace ninfer::models::mistral5::detail {

// An MTP round over k + 1 columns that drafts k tokens.
execution::MtpCausalAttentionEnvelopes
mtp_causal_attention_envelopes(std::uint32_t max_frontier, std::uint32_t k, std::uint32_t capacity);
// A round that verifies `width` columns and then drafts `drafts` (an MTP round: width ==
// drafts + 1; a prompt-lookup round verifies a wider window).
execution::MtpCausalAttentionEnvelopes mtp_causal_attention_envelopes(std::uint32_t max_frontier,
                                                                      std::uint32_t width,
                                                                      std::uint32_t drafts,
                                                                      std::uint32_t capacity);

} // namespace ninfer::models::mistral5::detail
