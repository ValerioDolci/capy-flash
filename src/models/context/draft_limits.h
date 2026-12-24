#pragma once

#include <cstdint>

namespace ninfer::models::context {

// Columns of a verified MTP window past its anchor: the MTP's own drafts (--draft-tokens, at most
// 5) or a prompt-lookup window. A sequence keeps as many proposals for its next round.
inline constexpr std::uint32_t kMtpDecodeMaximumDrafts = 7;

} // namespace ninfer::models::context
