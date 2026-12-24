#pragma once

#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::text {

[[nodiscard]] RequestErrorKind constraint_error_kind(OutputConstraintKind kind);

// The vocabulary entry of control token `index` (0 .. 253): two bytes no text has, so that text
// spelling the token never passes for it. A vocabulary that uses it leaves the ordinary tokens with
// the byte 0xFF out (constraint_vocabulary, models/output_constraint.h); valid UTF-8 has none.
[[nodiscard]] std::string control_spelling(std::size_t index);

// The form of the generated turn around its constrained content, in vocabulary bytes:
//   (reasoning_open TEXT reasoning_close)* content_open CONTENT content_close
// The reasoning TEXT is free, up to the first reasoning_close. Without a content_open the content
// follows the first reasoning_close: at most one reasoning. The default is the content alone.
struct TurnFrame {
    std::string reasoning_open;  // empty: the model opens no reasoning message
    std::string reasoning_close; // empty: the turn has no reasoning
    std::string content_open;
    std::string content_close;
    // Where the prompt leaves the turn: inside a reasoning TEXT, or after the bytes `opened` of a
    // message's opening.
    bool in_reasoning = false;
    std::string opened;
};

// One immutable vocabulary/compiler per model; one transactional matcher per request.
class GrammarSession {
public:
    ~GrammarSession();
    GrammarSession(GrammarSession&&) noexcept;
    GrammarSession& operator=(GrammarSession&&) noexcept;
    [[nodiscard]] std::uint32_t masks(std::span<const std::int32_t> drafts,
                                      std::span<std::uint32_t> words);
    void accept(std::int32_t token);
    void accept(std::span<const std::int32_t> tokens);
    void confirm() noexcept;
    void discard();
    [[nodiscard]] std::size_t mask_words() const noexcept;
    void observe(bool timings, double prepare_seconds = 0.0) noexcept;
    void uploaded(std::size_t bytes) noexcept;
    [[nodiscard]] ConstraintObservation observation() const;
    // Set when the matcher exceeded its time or memory budget (OutputConstraintLimits).
    // From then on masks() reports every position dead, so the Engine closes only this request;
    // accept() refuses only after a step interrupted inside the parser.
    [[nodiscard]] const std::string* budget_failure() const noexcept;

private:
    class Impl;
    explicit GrammarSession(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
    friend class GrammarCompiler;
};

class GrammarCompiler {
public:
    // Empty entries explicitly identify forbidden/special IDs. EOS is supplied separately.
    // limits: compilation deadline and concurrency, matcher budgets of the sessions, input limits
    // (text/constraint_limits.h). cache_bytes bounds the compiled grammar cache.
    GrammarCompiler(std::vector<std::string> vocabulary, std::vector<std::int32_t> eos,
                    std::size_t cache_bytes, const OutputConstraintLimits& limits = {});
    ~GrammarCompiler();
    // The matcher of a turn of the form `frame`, after `continuation`. A reasoning_close that
    // begins with a control token is also legal between messages and inside an unfinished opening:
    // a thinking budget may cut the turn there.
    [[nodiscard]] std::unique_ptr<GrammarSession> compile_turn(const OutputConstraint& constraint,
                                                               const TurnFrame& frame,
                                                               std::string_view continuation);
    // The frame of a prompt that leaves a reasoning text open (`reasoning_close`; empty: none).
    [[nodiscard]] std::unique_ptr<GrammarSession> compile(const OutputConstraint& constraint,
                                                          std::string_view reasoning_close,
                                                          std::string_view continuation);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::text
