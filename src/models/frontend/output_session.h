#pragma once

#include "models/frontend/published_output.h"
#include "models/frontend/turn_output.h"
#include "models/output_constraint.h"
#include "ninfer/types.h"
#include "runtime/contract/request.h"

#include <concepts>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models {

// A family's reader of one generated turn, token by token. It is a value: a preview copies it.
template <class T>
concept GeneratedTurn =
    std::copyable<T> && requires(T turn, const T& reader, TokenId token, ToolCallRegionEnd end) {
        typename T::Tokenizer;
        // Text goes out after each token; otherwise once for the tokens of an Engine step, where
        // the step ends.
        { T::kPublishesEachToken } -> std::convertible_to<bool>;
        // Reads one token; true when it ends the turn.
        { turn.push(token) } -> std::same_as<bool>;
        // What the tokens since the last call published.
        { turn.take_deltas() } -> std::same_as<std::vector<OutputDelta>>;
        // Ends the turn; the deltas not taken yet come first.
        { turn.finish(end) } -> std::same_as<OutputTerminal>;
        // The next model token counts toward the thinking budget.
        { reader.thinking() } -> std::same_as<bool>;
        // Inside a reasoning message.
        { reader.in_reasoning() } -> std::same_as<bool>;
    };

// A session's inputs.
template <class Turn>
struct OutputSessionStart {
    std::shared_ptr<const typename Turn::Tokenizer> tokenizer; // outlives the turn's use of it
    Turn turn;
    // The model's stop tokens included (merge_stop_policy).
    StopPolicy policy;
    // The tokens' text as it is, all on the content channel, without the turn.
    bool raw = false;
    std::optional<std::uint32_t> thinking_budget;
    std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens;
    // A continuation: the generated tokens that already belong to the prompt.
    std::span<const TokenId> resume_tokens;
    OutputMatcher matcher;
};

// One request's generated output behind the Engine's contract: stop tokens and stop strings, the
// thinking budget, structured output and the preview/commit transactions. How the tokens of the
// family's turn read as reasoning, content and tool calls is the Turn's. The family's file that
// defines it instantiates the session, with output_session_impl.h:
//   template class ninfer::models::OutputSession<frontend::Turn>;
//
// Every preview_*() opens a transaction on a copy of the state; commit_preview() keeps it and
// returns what it published, discard_preview() drops it. When the thinking budget is spent the
// Engine writes pending_control_tokens(), the family's own way out of its reasoning, and the reply
// goes on as the answer.
template <class Turn>
class OutputSession {
public:
    OutputSession() noexcept;
    // Not a constructor: the turn's type is complete only where the family makes a session.
    [[nodiscard]] static OutputSession begin(OutputSessionStart<Turn> start);
    ~OutputSession();
    OutputSession(OutputSession&&) noexcept;
    OutputSession& operator=(OutputSession&&) noexcept;

    OutputSession(const OutputSession&)            = delete;
    OutputSession& operator=(const OutputSession&) = delete;

    [[nodiscard]] runtime::OutputDecision preview_model(std::span<const TokenId> tokens,
                                                        std::uint32_t total_budget_remaining,
                                                        FinishReason limit_reason);
    [[nodiscard]] std::uint32_t
    model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept;
    [[nodiscard]] std::span<const TokenId> pending_control_tokens() const noexcept;

    [[nodiscard]] bool control_completes_close() const noexcept { return false; }

    [[nodiscard]] std::uint32_t control_suffix_tokens() const noexcept;
    [[nodiscard]] runtime::OutputDecision preview_control(std::span<const TokenId> tokens,
                                                          std::uint32_t total_budget_remaining);
    void validate_generation_capacity(std::uint32_t effective_output_tokens) const;
    [[nodiscard]] runtime::OutputDecision preview_terminal(FinishReason reason);
    [[nodiscard]] PublishedOutput commit_preview();
    void discard_preview() noexcept;

    // Structured output: whether a grammar constrains the answer, and the masks of the tokens it
    // admits after the committed output and after each of `drafts` (text::GrammarSession::masks).
    [[nodiscard]] bool constrained() const noexcept;
    [[nodiscard]] std::uint32_t grammar_masks(std::span<const TokenId> drafts,
                                              std::span<std::uint32_t> words);
    [[nodiscard]] RequestError constraint_error(std::string dead_end) const;
    [[nodiscard]] std::vector<GeneratedToolCall> take_tool_calls() noexcept;
    [[nodiscard]] ToolCallParseDiagnostics tool_call_parse_diagnostics() const noexcept;
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept;
    [[nodiscard]] ThinkingBudgetStats thinking_stats() const noexcept;
    [[nodiscard]] std::optional<std::string> matched_stop_string() const;

private:
    class Impl;
    explicit OutputSession(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models
