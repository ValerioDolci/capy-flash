#pragma once

#include "runtime/contract/prepared_context.h"
#include "runtime/contract/resources.h"

#include "models/qwen3_5/frontend/frontend.h"
#include "models/vision/prompt_media.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer::models::qwen3_5 {

namespace frontend {
struct ToolCallOutputContract;
}

inline constexpr std::size_t kPreparedVisionPatchFeatures = 3ULL * 2ULL * 16ULL * 16ULL;
// The prompt ceiling (FrontendOptions::max_prompt_vision_tokens) and the one-item execution
// capacity are distinct: one prepared prompt retains several media items, which pass through the
// Vision tower one at a time.
inline constexpr std::uint64_t kMaximumVisionItemTokens = 16'384;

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
    // same GDN decomposition; they are not capture requests by themselves.
    std::vector<std::uint32_t> rewrite_execution_frontiers;
};

// The context-cache identity of a prepared prompt (runtime/contract/prepared_context.h).
using runtime::kPreparedSessionKeyCapacity;
using runtime::PreparedCacheOpportunity;
using runtime::PreparedContextCache;
using runtime::PreparedSessionKey;

struct PrepareStats {
    double seconds                       = 0.0;
    double media_preprocess_seconds      = 0.0;
    double media_preprocess_work_seconds = 0.0;
    double tokenize_seconds              = 0.0;
    std::size_t media_items              = 0;
    std::size_t media_bytes              = 0;
    std::uint64_t raw_patches            = 0;
    std::uint64_t vision_tokens          = 0;
    std::uint64_t attention_pairs        = 0; // Informational; not enforced against any budget.
    std::size_t patch_bytes              = 0;
    std::size_t media_cache_hits         = 0;
    std::size_t media_cache_misses       = 0;
    std::size_t media_singleflight_waits = 0;
    std::size_t built_patch_bytes        = 0;
    std::size_t reused_patch_bytes       = 0;
};

struct PreparedPromptData {
    std::vector<TokenId> token_ids;
    std::vector<std::uint8_t> token_types;
    std::vector<std::int32_t> positions;
    std::int32_t rope_delta = 0;
    // One immutable payload per Vision item, in the same order as vision_items.
    std::vector<std::shared_ptr<const vision::Payload>> media_payloads;
    std::vector<vision::Item> vision_items;
    PromptIdentity identity;
    PreparedContextCache context_cache;
    std::shared_ptr<const frontend::ToolCallOutputContract> tool_call_output;
    bool starts_in_reasoning = false;
    // Structured output admission (frontend/output_constraint.cpp): tools are declared for this
    // turn; the prompt continues an assistant message (ContinueFinalAssistant or a reasoning-close
    // continuation).
    bool has_active_tools = false;
    bool continuation     = false;
    PrepareStats prepare;

    [[nodiscard]] std::span<const std::int32_t> position_axis(int axis) const;

    [[nodiscard]] bool has_media() const noexcept { return !vision_items.empty(); }

    // Payload slots remain indexed one-to-one with vision_items for the lifetime of the prompt.
    // Releasing host storage must not destroy that structural identity while a Vision prefill
    // session can still revisit the same item in a later Text chunk.
    void release_all_media_payloads() noexcept {
        for (auto& payload : media_payloads) { payload.reset(); }
    }
};

class PreparedPromptAccess {
public:
    [[nodiscard]] static const PreparedPromptData& view(const PreparedPrompt& prompt);
    [[nodiscard]] static PreparedPromptData take(PreparedPrompt&& prompt);
    [[nodiscard]] static PreparedPrompt wrap(PreparedPromptData&& data);
};

} // namespace ninfer::models::qwen3_5
