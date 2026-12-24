#pragma once

#include "models/context/prompt.h"

#include <string>
#include <vector>

namespace ninfer::models::mistral5 {

using context::kPreparedSessionKeyCapacity;
using context::PreparedCacheOpportunity;
using context::PreparedContextCache;
using context::PreparedPrompt;
using context::PreparedPromptAccess;
using context::PreparedPromptData;
using context::PreparedSessionKey;
using context::PrepareStats;
using context::PromptIdentity;
using context::RewriteCheckpointKind;
using context::RewriteCheckpointSpec;

// What the output session of this family needs after the prompt
// (PreparedPromptData::frontend_state).
struct ChatPromptState final : context::PromptFrontendState {
    bool chat = false; // a rendered conversation, not a token prompt
    // Tool names declared but removed for this turn: calls naming them stay content.
    std::vector<std::string> filtered_out_tool_names;
    // prepare_continuation: the tokens appended after the chat prompt, replayed into the output
    // session so decoding resumes in the state they leave.
    std::vector<TokenId> resume_tokens;
};

} // namespace ninfer::models::mistral5
