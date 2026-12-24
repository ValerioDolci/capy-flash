#include "models/output_constraint.h"

#include "runtime/contract/request.h"

#include <stdexcept>
#include <utility>

namespace ninfer::models {

ConstraintCompiler::ConstraintCompiler(std::function<std::vector<std::string>()> vocabulary,
                                       std::vector<TokenId> eos,
                                       const OutputConstraintLimits& limits)
    : vocabulary_(std::move(vocabulary)), eos_(std::move(eos)), limits_(limits) {}

ConstraintCompiler::~ConstraintCompiler() = default;

std::unique_ptr<text::GrammarSession>
ConstraintCompiler::compile(const OutputConstraint& constraint,
                            const text::TurnFrame& frame) const {
    std::call_once(once_, [&] {
        compiler_ = std::make_unique<text::GrammarCompiler>(vocabulary_(), eos_,
                                                            limits_.cache_bytes, limits_);
    });
    try {
        return compiler_->compile_turn(constraint, frame, {});
    } catch (const RequestError&) { throw; } catch (const std::invalid_argument& error) {
        throw RequestError(text::constraint_error_kind(constraint.kind), error.what());
    }
}

void validate_tool_choice(const ToolChoice& tool_choice) {
    if (tool_choice.mode == ToolChoiceMode::Required || tool_choice.allowed_names ||
        !tool_choice.parallel || tool_choice.constraints != ToolConstraintMode::Automatic) {
        throw RequestError(RequestErrorKind::InvalidToolConstraint,
                           "tool_choice selection, cardinality and strict tool constraints are not "
                           "supported by this engine yet",
                           {}, RequestErrorSource::Tools);
    }
}

void require_constrainable(bool active_tools, bool continuation, const StopPolicy& caller_stop,
                           const OutputOptions& output) {
    if (active_tools) {
        throw RequestError(RequestErrorKind::UnsupportedOutputCombination,
                           "output constraints cannot be combined with active tools yet");
    }
    if (continuation) {
        // The matcher would have to start inside the rendered prefix.
        throw RequestError(RequestErrorKind::UnsupportedOutputCombination,
                           "output constraints cannot continue an assistant message");
    }
    if (!caller_stop.strings.empty() || !caller_stop.token_ids.empty() ||
        !caller_stop.include_model_defaults || caller_stop.publish_stop_token) {
        throw RequestError(RequestErrorKind::UnsupportedOutputCombination,
                           "output constraints end at the model EOS and cannot use custom stops",
                           "stop");
    }
    if (output.raw || output.preserve_special_tokens) {
        throw RequestError(RequestErrorKind::UnsupportedOutputCombination,
                           "output constraints require text output without raw or special tokens");
    }
}

std::uint32_t OutputMatcher::masks(std::span<const TokenId> drafts,
                                   std::span<std::uint32_t> words) {
    if (!grammar_) { throw std::logic_error("mask requested for unconstrained output"); }
    return grammar_->masks(drafts, words);
}

RequestError OutputMatcher::error(std::string dead_end) const {
    if (grammar_) {
        if (const std::string* failure = grammar_->budget_failure()) {
            return RequestError(RequestErrorKind::ConstraintBudgetExceeded, *failure);
        }
    }
    return RequestError(RequestErrorKind::ConstraintDeadEnd, std::move(dead_end));
}

void OutputMatcher::accept(std::span<const TokenId> tokens) {
    if (!grammar_ || tokens.empty()) { return; }
    try {
        grammar_->accept(tokens);
    } catch (const std::exception& error) {
        grammar_->discard();
        throw runtime::ConstraintViolation(error.what());
    }
}

void OutputMatcher::confirm() noexcept {
    if (grammar_) { grammar_->confirm(); }
}

void OutputMatcher::discard() noexcept {
    if (!grammar_) { return; }
    try {
        grammar_->discard();
    } catch (...) {}
}

} // namespace ninfer::models
