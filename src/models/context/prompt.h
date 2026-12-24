#pragma once

// The prepared prompt of the paged-KV families: what a family's frontend hands to the Program
// and to its own output session, and what the context store reads to match, plan and cut it.

#include "models/vision/prompt_media.h"
#include "ninfer/types.h"
#include "runtime/contract/prepared_context.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::models::context {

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
    // same decomposition of the recurrent state; they are not capture requests by themselves.
    std::vector<std::uint32_t> rewrite_execution_frontiers;
};

// The context-cache identity of a prepared prompt (runtime/contract/prepared_context.h).
using runtime::kPreparedSessionKeyCapacity;
using runtime::PreparedCacheOpportunity;
using runtime::PreparedContextCache;
using runtime::PreparedSessionKey;

// How a family places the rows of a prompt.
enum class PromptGeometry : std::uint8_t {
    // A row's position is its index. The rows of a media item are ordinary rows: a prefix may end
    // between them.
    Sequential,
    // Each row carries its token type and three M-RoPE positions (token_types, positions). A
    // prefix covers a media item whole or not at all.
    MRoPE,
};

struct PrepareStats : PromptPreparationStats {
    std::uint64_t attention_pairs = 0; // Informational; not enforced against any budget.
};

// What a family's frontend keeps beside the prompt for its output session. The Program carries it
// and never reads it.
struct PromptFrontendState {
    virtual ~PromptFrontendState() = default;
};

struct PreparedPromptData {
    std::vector<TokenId> token_ids;
    PromptGeometry geometry = PromptGeometry::Sequential;
    // M-RoPE only: one type per row, and the three position axes one after the other.
    std::vector<std::uint8_t> token_types;
    std::vector<std::int32_t> positions;
    std::int32_t rope_delta = 0;
    // One immutable payload per Vision item, in the same order as vision_items.
    std::vector<std::shared_ptr<const vision::Payload>> media_payloads;
    std::vector<vision::Item> vision_items;
    PromptIdentity identity;
    PreparedContextCache context_cache;
    std::shared_ptr<const PromptFrontendState> frontend_state;
    bool starts_in_reasoning = false;
    bool may_open_reasoning  = false; // PromptSummary::may_open_reasoning
    // Structured output admission: tools are declared for this turn; the prompt continues an
    // assistant message (ContinueFinalAssistant or prepare_continuation).
    bool has_active_tools = false;
    bool continuation     = false;
    PrepareStats prepare;

    [[nodiscard]] bool has_media() const noexcept { return !vision_items.empty(); }

    // One position axis of an M-RoPE prompt.
    [[nodiscard]] std::span<const std::int32_t> position_axis(int axis) const {
        if (axis < 0 || axis >= 3 || positions.size() != token_ids.size() * 3) {
            throw std::out_of_range("invalid prepared-prompt position axis");
        }
        return std::span<const std::int32_t>(positions).subspan(
            static_cast<std::size_t>(axis) * token_ids.size(), token_ids.size());
    }

    // The rows' metadata has the shape its geometry asks for.
    [[nodiscard]] bool well_formed() const noexcept {
        return geometry == PromptGeometry::Sequential ||
               (token_types.size() == token_ids.size() && positions.size() == 3 * token_ids.size());
    }

    // Payload slots remain indexed one-to-one with vision_items for the lifetime of the prompt.
    // Releasing host storage must not destroy that structural identity while a Vision prefill
    // session can still revisit the same item in a later Text chunk.
    void release_all_media_payloads() noexcept {
        for (auto& payload : media_payloads) { payload.reset(); }
    }
};

class PreparedPrompt {
public:
    PreparedPrompt() noexcept = default;

    explicit PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept
        : data_(std::move(data)) {}

    [[nodiscard]] PromptSummary summary() const {
        if (data_ == nullptr) { throw std::logic_error("prepared prompt is empty"); }
        if (data_->token_ids.size() > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("prompt token count exceeds uint32");
        }
        return PromptSummary{
            .starts_in_reasoning = data_->starts_in_reasoning,
            .prompt_tokens       = static_cast<std::uint32_t>(data_->token_ids.size()),
            .has_media           = data_->has_media(),
            .may_open_reasoning  = data_->may_open_reasoning,
        };
    }

    [[nodiscard]] PromptPreparationStats preparation_stats() const noexcept {
        return data_ != nullptr ? PromptPreparationStats(data_->prepare) : PromptPreparationStats{};
    }

    [[nodiscard]] std::span<const TokenId> token_ids() const noexcept {
        return data_ != nullptr ? std::span<const TokenId>(data_->token_ids)
                                : std::span<const TokenId>{};
    }

    [[nodiscard]] explicit operator bool() const noexcept { return data_ != nullptr; }

private:
    std::unique_ptr<PreparedPromptData> data_;

    friend class PreparedPromptAccess;
};

// The prompt's data, for the frontends that make it and the Program that runs it. Engine code
// holds a PreparedPrompt and sees only its summary.
class PreparedPromptAccess {
public:
    [[nodiscard]] static const PreparedPromptData& view(const PreparedPrompt& prompt) {
        if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
        return *prompt.data_;
    }

    [[nodiscard]] static PreparedPromptData& edit(PreparedPrompt& prompt) {
        if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
        return *prompt.data_;
    }

    [[nodiscard]] static PreparedPromptData take(PreparedPrompt&& prompt) {
        if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
        PreparedPromptData data = std::move(*prompt.data_);
        prompt.data_.reset();
        return data;
    }

    [[nodiscard]] static PreparedPrompt wrap(PreparedPromptData&& data) {
        return PreparedPrompt(std::make_unique<PreparedPromptData>(std::move(data)));
    }
};

} // namespace ninfer::models::context
