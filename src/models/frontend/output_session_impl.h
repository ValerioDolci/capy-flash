#pragma once

// The definitions of OutputSession, for the one file of a family that instantiates it.

#include "models/frontend/output_session.h"
#include "models/frontend/stop_strings.h"
#include "text/utf8_stream.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace ninfer::models {

template <class Turn>
class OutputSession<Turn>::Impl {
    static_assert(GeneratedTurn<Turn>);

public:
    // Committed (or previewed) decoding state; copied to open a preview.
    struct State {
        Turn turn;
        text::Utf8Stream raw;
        StopStringFilter filter;
        std::uint32_t model_thinking_tokens = 0;
        // Tokens accepted in the thinking phase or inside any later reasoning message.
        std::uint32_t reasoning_tokens = 0;
        std::uint32_t injected_tokens  = 0;
        bool control_pending           = false;
        bool applied                   = false;
        bool terminal                  = false;
        std::vector<GeneratedToolCall> tool_calls;
        ToolCallParseDiagnostics diagnostics;
    };

    explicit Impl(OutputSessionStart<Turn>&& start)
        : tokenizer(std::move(start.tokenizer)), policy(std::move(start.policy)),
          thinking_control_tokens(std::move(start.thinking_control_tokens)), raw(start.raw),
          budget(start.thinking_budget), state{.turn = std::move(start.turn)},
          matcher(std::move(start.matcher)) {
        if (budget && *budget == 0) {
            throw std::invalid_argument("thinking budget must be positive");
        }
        for (const TokenId token : start.resume_tokens) {
            if (state.turn.push(token)) {
                throw std::invalid_argument("continuation tokens end the assistant turn");
            }
        }
        (void)state.turn.take_deltas();
    }

    [[nodiscard]] bool stop_token(TokenId token) const {
        return std::ranges::find(policy.token_ids, token) != policy.token_ids.end();
    }

    void open_preview() {
        if (state.terminal) { throw std::logic_error("output session is already terminal"); }
        if (preview) { throw std::logic_error("output session already has a preview"); }
        preview.emplace(state);
        preview_output.clear();
    }

    // Ends the output: the turn publishes the text it held, then the held stop-string prefixes
    // follow. After a stop string nothing more is published.
    void terminalize(State& state, PublishedOutput& out, ToolCallRegionEnd end,
                     bool after_stop_string) const {
        OutputTerminal terminal = state.turn.finish(end);
        if (!after_stop_string) {
            const std::string raw_tail = state.raw.finish();
            (void)state.filter.feed(policy, out, OutputChannel::Content, raw_tail, false);
            (void)state.filter.feed(policy, out, terminal.deltas, false);
            state.filter.flush(out);
        }
        state.filter.drop();
        state.tool_calls  = std::move(terminal.tool_calls);
        state.diagnostics = terminal.diagnostics;
        state.terminal    = true;
    }

    // The tokens of one Engine step through `state`: stop tokens and the output and thinking
    // budgets act per token. `stop_string` reports a stop string found in the turn's text; when
    // that text goes out once per step, the token that completed it is not known yet.
    runtime::OutputDecision step(State& state, PublishedOutput& out,
                                 std::span<const TokenId> tokens,
                                 std::uint32_t total_budget_remaining, FinishReason limit_reason,
                                 bool& stop_string) const {
        stop_string         = false;
        const auto decision = [](std::size_t count, FinishReason reason,
                                 runtime::ContinuationAction continuation =
                                     runtime::ContinuationAction::Decode) {
            return runtime::OutputDecision{.accepted_tokens = static_cast<std::uint32_t>(count),
                                           .finish_reason   = reason,
                                           .continuation    = continuation,
                                           .prefix_execution_split_after = std::nullopt};
        };
        const auto publish = [&] {
            if (raw || !state.filter.feed(policy, out, state.turn.take_deltas(), true)) {
                return false;
            }
            terminalize(state, out, ToolCallRegionEnd::Cut, true);
            stop_string = true;
            return true;
        };
        for (std::size_t index = 0; index < tokens.size(); ++index) {
            const std::size_t count = index + 1;
            const TokenId token     = tokens[index];
            if (stop_token(token)) {
                if (publish()) { return decision(index, FinishReason::StopString); }
                if (raw && policy.publish_stop_token) {
                    (void)state.filter.feed(policy, out, OutputChannel::Content,
                                            state.raw.push(tokenizer->decode_token_bytes(token)),
                                            false);
                }
                terminalize(state, out, ToolCallRegionEnd::ModelStop, false);
                return decision(count, FinishReason::StopToken);
            }
            if (raw) {
                if (state.filter.feed(policy, out, OutputChannel::Content,
                                      state.raw.push(tokenizer->decode_token_bytes(token)), true)) {
                    terminalize(state, out, ToolCallRegionEnd::Cut, true);
                    return decision(count, FinishReason::StopString);
                }
            } else {
                const bool thinking = state.turn.thinking();
                if (thinking) { ++state.model_thinking_tokens; }
                if (thinking || state.turn.in_reasoning()) { ++state.reasoning_tokens; }
                const bool ended = state.turn.push(token);
                if constexpr (Turn::kPublishesEachToken) {
                    if (publish()) { return decision(count, FinishReason::StopString); }
                }
                if (ended) {
                    terminalize(state, out, ToolCallRegionEnd::ModelStop, false);
                    return decision(count, FinishReason::StopToken);
                }
            }
            if (count == total_budget_remaining) {
                if (publish()) { return decision(count, FinishReason::StopString); }
                terminalize(state, out, ToolCallRegionEnd::Cut, false);
                return decision(count, limit_reason);
            }
            if (budget && !state.applied && state.turn.thinking() &&
                state.model_thinking_tokens >= *budget) {
                if (publish()) { return decision(count, FinishReason::StopString); }
                state.control_pending = true;
                return decision(count, FinishReason::None,
                                runtime::ContinuationAction::ApplyTargetControl);
            }
        }
        if (publish()) { return decision(tokens.size(), FinishReason::StopString); }
        return decision(tokens.size(), FinishReason::None);
    }

    std::shared_ptr<const typename Turn::Tokenizer> tokenizer;
    StopPolicy policy;
    std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens;
    bool raw = false;
    std::optional<std::uint32_t> budget;
    State state;
    std::optional<State> preview;
    PublishedOutput preview_output;
    OutputMatcher matcher;
};

template <class Turn>
OutputSession<Turn>::OutputSession() noexcept = default;
template <class Turn>
OutputSession<Turn>::~OutputSession() = default;
template <class Turn>
OutputSession<Turn>::OutputSession(OutputSession&&) noexcept = default;
template <class Turn>
OutputSession<Turn>& OutputSession<Turn>::operator=(OutputSession&&) noexcept = default;

template <class Turn>
OutputSession<Turn>::OutputSession(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

template <class Turn>
OutputSession<Turn> OutputSession<Turn>::begin(OutputSessionStart<Turn> start) {
    return OutputSession(std::make_unique<Impl>(std::move(start)));
}

template <class Turn>
runtime::OutputDecision OutputSession<Turn>::preview_model(std::span<const TokenId> tokens,
                                                           std::uint32_t total_budget_remaining,
                                                           FinishReason limit_reason) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (impl_->state.control_pending) {
        throw std::logic_error("model output cannot advance while thinking control is pending");
    }
    if (tokens.empty()) {
        throw std::invalid_argument("cannot preview an empty generated-token round");
    }
    if (tokens.size() > total_budget_remaining) {
        throw std::invalid_argument("generated-token round exceeds the remaining budget");
    }
    if (limit_reason != FinishReason::OutputLimit &&
        limit_reason != FinishReason::ContextCapacity &&
        limit_reason != FinishReason::KvCacheCapacity) {
        throw std::invalid_argument("generated-token budget has an invalid limit reason");
    }
    impl_->open_preview();
    bool stop_string = false;
    const runtime::OutputDecision decision =
        impl_->step(*impl_->preview, impl_->preview_output, tokens, total_budget_remaining,
                    limit_reason, stop_string);
    if (Turn::kPublishesEachToken || !stop_string || decision.accepted_tokens == 0) {
        impl_->matcher.accept(tokens.first(decision.accepted_tokens));
        return decision;
    }
    // The step's text holds a stop string: the output ends with the first token that completes
    // it, as a step ending there publishes it (the step of all accepted tokens does).
    for (std::uint32_t count = 1;; ++count) {
        typename Impl::State trial = impl_->state;
        PublishedOutput out;
        const runtime::OutputDecision shorter = impl_->step(
            trial, out, tokens.first(count), total_budget_remaining, limit_reason, stop_string);
        if (stop_string || count >= decision.accepted_tokens) {
            *impl_->preview       = std::move(trial);
            impl_->preview_output = std::move(out);
            return shorter;
        }
    }
}

template <class Turn>
std::uint32_t OutputSession<Turn>::model_token_budget_remaining(
    std::uint32_t total_budget_remaining) const noexcept {
    if (impl_ == nullptr || !impl_->budget || impl_->state.applied) {
        return total_budget_remaining;
    }
    if (impl_->state.control_pending) { return 0; }
    if (!impl_->state.turn.thinking()) { return total_budget_remaining; }
    return std::min(total_budget_remaining,
                    *impl_->budget - std::min(*impl_->budget, impl_->state.model_thinking_tokens));
}

template <class Turn>
std::span<const TokenId> OutputSession<Turn>::pending_control_tokens() const noexcept {
    if (impl_ == nullptr || !impl_->state.control_pending) { return {}; }
    return *impl_->thinking_control_tokens;
}

template <class Turn>
std::uint32_t OutputSession<Turn>::control_suffix_tokens() const noexcept {
    if (impl_ == nullptr || !impl_->budget || impl_->state.applied ||
        !(impl_->state.turn.thinking() || impl_->state.control_pending)) {
        return 0;
    }
    return static_cast<std::uint32_t>(impl_->thinking_control_tokens->size());
}

template <class Turn>
runtime::OutputDecision OutputSession<Turn>::preview_control(std::span<const TokenId> tokens,
                                                             std::uint32_t total_budget_remaining) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    const std::span<const TokenId> expected = pending_control_tokens();
    if (expected.empty() || !std::ranges::equal(tokens, expected)) {
        throw std::invalid_argument("thinking control preview requires the exact pending span");
    }
    if (tokens.size() > total_budget_remaining) {
        throw std::invalid_argument("thinking control span exceeds the remaining output budget");
    }
    impl_->open_preview();
    typename Impl::State& state = *impl_->preview;
    // The control span is not model-origin thinking: it is not counted.
    for (const TokenId token : tokens) { (void)state.turn.push(token); }
    (void)state.filter.feed(impl_->policy, impl_->preview_output, state.turn.take_deltas(), false);
    if (state.turn.thinking() || state.turn.in_reasoning()) {
        throw std::logic_error("thinking control did not close the reasoning");
    }
    impl_->matcher.accept(tokens);
    state.control_pending = false;
    state.applied         = true;
    state.injected_tokens = static_cast<std::uint32_t>(tokens.size());
    return runtime::OutputDecision{.accepted_tokens = static_cast<std::uint32_t>(tokens.size())};
}

template <class Turn>
void OutputSession<Turn>::validate_generation_capacity(
    std::uint32_t effective_output_tokens) const {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (!impl_->budget || effective_output_tokens <= *impl_->budget) { return; }
    const std::uint64_t remaining = std::uint64_t{effective_output_tokens} - *impl_->budget;
    if (remaining < impl_->thinking_control_tokens->size() + 1U) {
        throw std::invalid_argument(
            "effective output capacity after the thinking budget must fit the complete control "
            "suffix and one post-close model token");
    }
}

template <class Turn>
runtime::OutputDecision OutputSession<Turn>::preview_terminal(FinishReason reason) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    if (reason == FinishReason::None || reason == FinishReason::StopString ||
        reason == FinishReason::StopToken) {
        throw std::invalid_argument("invalid between-round terminal decoder reason");
    }
    impl_->open_preview();
    impl_->preview->control_pending = false;
    impl_->terminalize(*impl_->preview, impl_->preview_output, ToolCallRegionEnd::Cut, false);
    return runtime::OutputDecision{.accepted_tokens = 0, .finish_reason = reason};
}

template <class Turn>
PublishedOutput OutputSession<Turn>::commit_preview() {
    if (impl_ == nullptr || !impl_->preview) {
        throw std::logic_error("output session has no preview to commit");
    }
    impl_->state = std::move(*impl_->preview);
    impl_->preview.reset();
    impl_->matcher.confirm();
    PublishedOutput output = std::move(impl_->preview_output);
    impl_->preview_output.clear();
    return output;
}

template <class Turn>
void OutputSession<Turn>::discard_preview() noexcept {
    if (impl_ == nullptr) { return; }
    impl_->matcher.discard();
    impl_->preview.reset();
    impl_->preview_output.clear();
}

template <class Turn>
bool OutputSession<Turn>::constrained() const noexcept {
    return impl_ != nullptr && impl_->matcher;
}

template <class Turn>
std::uint32_t OutputSession<Turn>::grammar_masks(std::span<const TokenId> drafts,
                                                 std::span<std::uint32_t> words) {
    if (!constrained()) { throw std::logic_error("mask requested for unconstrained output"); }
    return impl_->matcher.masks(drafts, words);
}

template <class Turn>
RequestError OutputSession<Turn>::constraint_error(std::string dead_end) const {
    if (impl_ != nullptr) { return impl_->matcher.error(std::move(dead_end)); }
    return RequestError(RequestErrorKind::ConstraintDeadEnd, std::move(dead_end));
}

template <class Turn>
std::vector<GeneratedToolCall> OutputSession<Turn>::take_tool_calls() noexcept {
    return impl_ != nullptr ? std::move(impl_->state.tool_calls) : std::vector<GeneratedToolCall>{};
}

template <class Turn>
ToolCallParseDiagnostics OutputSession<Turn>::tool_call_parse_diagnostics() const noexcept {
    return impl_ != nullptr ? impl_->state.diagnostics : ToolCallParseDiagnostics{};
}

template <class Turn>
std::uint32_t OutputSession<Turn>::reasoning_tokens() const noexcept {
    return impl_ != nullptr ? impl_->state.reasoning_tokens : 0;
}

template <class Turn>
ThinkingBudgetStats OutputSession<Turn>::thinking_stats() const noexcept {
    if (impl_ == nullptr) { return {}; }
    return ThinkingBudgetStats{.configured_budget     = impl_->budget,
                               .model_thinking_tokens = impl_->state.model_thinking_tokens,
                               .injected_tokens       = impl_->state.injected_tokens,
                               .applied               = impl_->state.applied};
}

template <class Turn>
std::optional<std::string> OutputSession<Turn>::matched_stop_string() const {
    if (impl_ == nullptr || !impl_->state.filter.matched()) { return std::nullopt; }
    return impl_->policy.strings.at(*impl_->state.filter.matched()).text;
}

} // namespace ninfer::models
