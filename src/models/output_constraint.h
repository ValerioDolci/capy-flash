#pragma once

// Structured output (constrained decoding) of the model frontends: the per-model grammar compiler,
// the request rules and the per-request matcher of an output session. The matcher itself is the
// text library (text/grammar.h).

#include "ninfer/types.h"
#include "text/grammar.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models {

// The decoded bytes of every token of `tokenizer` (vocab_size, is_valid_token, decoded_token), as
// the grammar reads them. Special and invalid ids stay empty, which forbids them, except
// `spelled_specials`, which stand for their text, and `controls`, which stand for
// text::control_spelling of their index. With `controls` the ordinary tokens holding the byte that
// marks them, which no UTF-8 text has, are forbidden too.
template <class Tokenizer>
[[nodiscard]] std::vector<std::string>
constraint_vocabulary(const Tokenizer& tokenizer, std::span<const TokenId> spelled_specials,
                      std::span<const TokenId> controls = {}) {
    const auto contains = [](std::span<const TokenId> ids, TokenId token) {
        for (const TokenId id : ids) {
            if (id == token) { return true; }
        }
        return false;
    };
    std::vector<std::string> vocabulary(tokenizer.vocab_size());
    for (std::size_t id = 0; id < vocabulary.size(); ++id) {
        const auto token = static_cast<TokenId>(id);
        if (!tokenizer.is_valid_token(token)) { continue; }
        const auto decoded = tokenizer.decoded_token(token);
        if (decoded.special && !contains(spelled_specials, token)) { continue; }
        std::string bytes(decoded.bytes);
        if (!controls.empty() && bytes.find('\xff') != std::string::npos) { continue; }
        vocabulary[id] = std::move(bytes);
    }
    for (std::size_t index = 0; index < controls.size(); ++index) {
        vocabulary.at(static_cast<std::size_t>(controls[index])) = text::control_spelling(index);
    }
    return vocabulary;
}

// One per model: the XGrammar vocabulary and compiler cache are built on the first constrained
// request, in the submitting thread, so an unconstrained server never pays for them.
class ConstraintCompiler {
public:
    // `vocabulary` (constraint_vocabulary) is called once, on the first compile(). EOS is licensed
    // only where the language is complete.
    ConstraintCompiler(std::function<std::vector<std::string>()> vocabulary,
                       std::vector<TokenId> eos, const OutputConstraintLimits& limits);
    ~ConstraintCompiler();
    ConstraintCompiler(const ConstraintCompiler&)            = delete;
    ConstraintCompiler& operator=(const ConstraintCompiler&) = delete;

    // RequestError when the constraint is rejected.
    [[nodiscard]] std::unique_ptr<text::GrammarSession> compile(const OutputConstraint& constraint,
                                                                const text::TurnFrame& frame) const;

private:
    std::function<std::vector<std::string>()> vocabulary_;
    std::vector<TokenId> eos_;
    OutputConstraintLimits limits_;
    mutable std::once_flag once_;
    mutable std::unique_ptr<text::GrammarCompiler> compiler_;
};

// Refuses (RequestError) any tool selection the engine would otherwise ignore: it has Auto and
// None.
void validate_tool_choice(const ToolChoice& tool_choice);

// Refuses (RequestError) what cannot go with an output constraint: active tools, an assistant
// continuation, custom stops, raw output or special tokens.
void require_constrainable(bool active_tools, bool continuation, const StopPolicy& caller_stop,
                           const OutputOptions& output);

// The matcher of one output session, which moves with the session's preview and commit. Without a
// grammar the session is unconstrained and accept(), confirm() and discard() do nothing.
class OutputMatcher {
public:
    OutputMatcher() = default;

    explicit OutputMatcher(std::unique_ptr<text::GrammarSession> grammar)
        : grammar_(std::move(grammar)) {}

    [[nodiscard]] explicit operator bool() const noexcept { return grammar_ != nullptr; }

    [[nodiscard]] std::uint32_t masks(std::span<const TokenId> drafts,
                                      std::span<std::uint32_t> words);
    // Why the request fails: its matcher's exhausted budget, else a dead end told by `dead_end`.
    [[nodiscard]] RequestError error(std::string dead_end) const;
    // Tentative advance over a previewed span. A refused token leaves the committed state unchanged
    // and is reported as runtime::ConstraintViolation (the Engine fails only this request).
    void accept(std::span<const TokenId> tokens);
    void confirm() noexcept;
    void discard() noexcept;

private:
    std::unique_ptr<text::GrammarSession> grammar_;
};

} // namespace ninfer::models
