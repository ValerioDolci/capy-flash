#pragma once

#include "core/tensor.h"
#include "models/mistral5/program/round_buffers.h"
#include "ninfer/types.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::mistral5::detail {

class ProgramImpl;

// The validation and diagnostic hooks of the decode and prompt rounds (EngineOptions::validation:
// top-2 and round logs, MTP calibration, oracle drafts, forced tokens, no drafts, extent cap).
// Built once when the Program is constructed; the Program keeps none when every hook is off, so a
// round tests one pointer per hook point. A new diagnostic is a member and a hook here.

// Throws when a knob that changes the generated tokens (forced tokens, frozen expert residency) is
// set without `options.enabled`.
void require_validation_opt_in(const ValidationOptions& options);

class ValidationHooks {
public:
    // Null when no hook is set. The token-changing ones (forced tokens, and the expert backend's
    // frozen residency) refuse to start without `options.enabled`.
    [[nodiscard]] static std::unique_ptr<ValidationHooks>
    from_options(const ValidationOptions& options, bool mtp, std::size_t public_token_count);
    ValidationHooks() = default;
    ~ValidationHooks();
    ValidationHooks(const ValidationHooks&)            = delete;
    ValidationHooks& operator=(const ValidationHooks&) = delete;

    // A hook that replaces or reads the sampled tokens is set: sampling must not be bypassed.
    [[nodiscard]] bool bypasses_sampling() const noexcept;

    [[nodiscard]] bool mtp_calib() const noexcept { return calib_file != nullptr; }

    // Prompt: the first token after the prompt (round log).
    void on_first_token(std::span<const TokenId> ledger, std::uint32_t prompt_tokens,
                        TokenId& token);

    // Ordinary round, after the round: forced tokens and top-2 of the round (`logits` = the
    // ordinary logits, one column per row).
    void after_ordinary_round(const ProgramImpl& program, std::span<const std::uint32_t> lanes,
                              TokenId* sampled_tokens, const Tensor& logits);
    // Ordinary round, one committed row: the round log line.
    void on_ordinary_commit(const ProgramImpl& program, std::uint32_t base_E, double seconds,
                            std::size_t ledger_size, TokenId& token, TokenId& sampled_token);

    // The verified extent: `proposed` capped by `limit` and by the validation caps.
    [[nodiscard]] std::uint32_t cap_mtp_extent(std::uint32_t proposed,
                                               std::uint32_t limit) const noexcept;
    // Oracle drafts of the row (`drafts`: draft_window entries).
    void override_mtp_drafts(std::span<const TokenId> ledger, std::uint32_t frontier,
                             std::uint32_t extent, TokenId* drafts) const;
    // MTP round, after the round: forced tokens and top-2 of every committed verification column
    // (`target_logits` = [vocab, width, rows]).
    void after_mtp_round(const ProgramImpl& program, std::span<const std::uint32_t> lanes,
                         std::uint32_t width, const std::int32_t* licensed_counts,
                         TokenId* licensed_tokens, const Tensor& target_logits);
    // MTP round, one committed row: the round log line.
    void on_mtp_commit(std::uint32_t base_E, std::uint32_t extent, std::int32_t accepted,
                       double seconds);
    // MTP commit of a row that drafts again: "extent accepted logp_1 .. logp_K" of its round.
    void write_mtp_calib(std::int32_t extent, std::uint32_t committed,
                         std::span<const float> draft_logprobs);

private:
    void log_round(char kind, std::uint32_t frontier, std::uint32_t extent, std::int32_t accepted,
                   double round_seconds);
    void force_tokens(std::span<const TokenId> ledger, TokenId* tokens, std::int32_t count) const;
    void write_top2(const Tensor& logits_column, std::uint32_t lane, std::uint32_t position,
                    int source);

    // Oracle drafts (validation.mtp_oracle): one whole token sequence per line (prompt +
    // a reference continuation). A round whose committed ledger is a prefix of a line drafts that
    // line's next tokens instead of the MTP proposals, so verification and the commit of long
    // accepted prefixes are exercised whatever the draft head's quality.
    std::vector<std::vector<TokenId>> mtp_oracle;
    // Forced tokens (validation.forced_tokens, same format): a round of a matching sequence
    // commits the file's tokens instead of its own choices (teacher forcing through the decode or
    // the verification route; with mtp_no_drafts one token per round). The logits and
    // the state the round computed are untouched: they depend only on the consumed tokens.
    std::vector<std::vector<TokenId>> forced_tokens;
    // validation.mtp_no_drafts: every round verifies its anchor alone (extent 0,
    // the fallback step), i.e. greedy decode through the verification route.
    bool mtp_no_drafts = false;
    // validation.mtp_extent_cap = k (validation/measurement): verify at most k proposals per
    // round in the K-wide window (the cost of a column at fixed drafting work).
    std::uint32_t mtp_extent_cap = mistral5::kMtpMaximumProposalDrafts;
    // validation.mtp_calibration_log (measurement): one line per verified MTP round, "extent
    // accepted logp_1 .. logp_K" (the proposals' own softmax log-probabilities).
    std::FILE* calib_file = nullptr;
    // Round log (validation.round_log, measurement): one line per decode round,
    // "<o|m> <frontier> <extent> <accepted> <round us> <host gap us>" (gap = previous round's
    // end -> this round's start, -1 for a request's first round).
    std::FILE* round_log = nullptr;
    std::chrono::steady_clock::time_point round_end{};
    bool round_follows = false;
    // validation.top2_log: one line per decoded position, the target's two
    // largest logits: lane position source(0 ordinary, 1 verify) id1 logit1 id2 logit2.
    std::FILE* top2_file    = nullptr;
    std::size_t top2_domain = 0;
};

} // namespace ninfer::models::mistral5::detail
