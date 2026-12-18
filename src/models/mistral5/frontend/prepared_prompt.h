#pragma once

#include "runtime/contract/prepared_context.h"

#include "models/mistral5/frontend/frontend.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::models::mistral5 {

enum class RewriteCheckpointKind : std::uint8_t {
    TurnClosure,
    ResponseReplay,
};

struct RewriteCheckpointSpec {
    RewriteCheckpointKind kind = RewriteCheckpointKind::TurnClosure;
    std::uint32_t frontier     = 0;
};

struct PromptIdentity {
    bool reusable = true;
    std::optional<RewriteCheckpointSpec> rewrite_checkpoint;
    // Exact token frontiers at which this serialization can agree with a typed rewrite captured
    // by an earlier turn. Prefill splits at these frontiers so resumed and root execution use the
    // same GDP decomposition; they are not capture requests by themselves.
    std::vector<std::uint32_t> rewrite_execution_frontiers;
};

// The context-cache identity of a prepared prompt (runtime/contract/prepared_context.h).
using runtime::kPreparedSessionKeyCapacity;
using runtime::PreparedCacheOpportunity;
using runtime::PreparedContextCache;
using runtime::PreparedSessionKey;

struct PrepareStats {
    double seconds          = 0.0;
    double tokenize_seconds = 0.0;
};

// The prepared prompt in the shape the Program reads (Qwen 3.5's without the Vision fields), with
// what the output session of this family needs after it.
struct PreparedPromptData {
    std::vector<TokenId> token_ids;
    PromptIdentity identity;
    PreparedContextCache context_cache;
    bool starts_in_reasoning = false;
    // Tools are declared for this turn; the prompt continues an assistant message
    // (ContinueFinalAssistant or prepare_continuation).
    bool has_active_tools = false;
    bool continuation     = false;
    PrepareStats prepare;
    // Tool names declared but removed for this turn: calls naming them stay content.
    std::vector<std::string> filtered_out_tool_names;
    // prepare_continuation: the tokens appended after the chat prompt, replayed into the output
    // session so decoding resumes in the state they leave.
    std::vector<TokenId> resume_tokens;
};

class PreparedPromptAccess {
public:
    [[nodiscard]] static const PreparedPromptData& view(const PreparedPrompt& prompt);
    [[nodiscard]] static PreparedPromptData take(PreparedPrompt&& prompt);
    [[nodiscard]] static PreparedPrompt wrap(PreparedPromptData&& data);
};

} // namespace ninfer::models::mistral5
