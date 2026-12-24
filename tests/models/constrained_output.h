#pragma once

// Structured output through a model frontend whose turn has messages delimited by control tokens
// (text::TurnFrame): the cases every such family must pass, over its real tokenizer. Every token
// is checked against the mask of its round before the session previews it, as the Engine does.

#include "ninfer/types.h"
#include "runtime/contract/request.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace constrained_output {

using ninfer::FinishReason;
using ninfer::OutputChannel;
using ninfer::OutputConstraint;
using ninfer::RequestError;
using ninfer::RequestErrorKind;
using ninfer::TokenId;

// The texts, control tokens spelled out, that frame a family's turn.
struct Family {
    std::string reasoning_open;  // after the prompt
    std::string reasoning_again; // a second reasoning message after reasoning_close; empty: none
    std::string reasoning_close;
    std::string content_open;         // after the prompt
    std::string content_after;        // after reasoning_close
    std::string content_close;        // before the stop token
    std::vector<std::string> foreign; // openings the frame must refuse at the turn's start
    std::vector<std::pair<std::string, TokenId>> marks; // the control tokens and their text
    std::string opening_as_text;                        // text that reads like the answer's opening
    TokenId eos = -1;
    // Whether the thinking budget counts the message's opening too.
    bool budget_counts_opening = true;
};

inline const char* const kSchema = R"({
  "type": "object",
  "properties": {
    "city": {"type": "string"},
    "count": {"type": "integer", "minimum": 0, "maximum": 1000},
    "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 4}
  },
  "required": ["city", "count", "tags"],
  "additionalProperties": false
})";

struct Transcript {
    std::string reasoning, content;
    std::optional<FinishReason> finish;
    std::optional<std::size_t> refused; // the first token the mask refused
};

template <class Frontend, class Prompt>
class Suite {
public:
    using Session = decltype(std::declval<const Frontend&>().make_output_session(
        std::declval<const Prompt&>(), {}));

    // `prompt(tools)` prepares a chat prompt with thinking on, with or without a tool.
    Suite(const Frontend& frontend, Family family, std::size_t vocab,
          std::function<Prompt(bool)> prompt, std::function<void(bool, const std::string&)> check)
        : frontend_(frontend), family_(std::move(family)), words_((vocab + 31U) / 32U),
          prompt_(std::move(prompt)), check_(std::move(check)) {}

    void run() {
        answers();
        text_that_spells_control_tokens();
        refused_tokens();
        budgets();
        budget_after_abandoned_opening();
        rejections();
        token_prompt();
    }

private:
    // `text` with the control tokens it spells.
    [[nodiscard]] std::vector<TokenId> ids(std::string_view text) const {
        std::vector<TokenId> out;
        while (!text.empty()) {
            std::size_t at                                 = std::string_view::npos;
            const std::pair<std::string, TokenId>* control = nullptr;
            for (const auto& mark : family_.marks) {
                if (const std::size_t found = text.find(mark.first); found < at) {
                    at      = found;
                    control = &mark;
                }
            }
            if (at != 0U) { append(out, frontend_.tokenize_text(text.substr(0, at))); }
            if (control == nullptr) { break; }
            out.push_back(control->second);
            text.remove_prefix(at + control->first.size());
        }
        return out;
    }

    // `text` character by character: ordinary tokens even where it spells a control token.
    [[nodiscard]] std::vector<TokenId> plain(std::string_view text) const {
        std::vector<TokenId> out;
        for (std::size_t begin = 0, end = 0; begin < text.size(); begin = end) {
            for (end = begin + 1; end < text.size() && (text[end] & 0xC0) == 0x80;) { ++end; }
            append(out, frontend_.tokenize_text(text.substr(begin, end - begin)));
        }
        return out;
    }

    static void append(std::vector<TokenId>& to, const std::vector<TokenId>& more) {
        to.insert(to.end(), more.begin(), more.end());
    }

    [[nodiscard]] static bool admits(std::span<const std::uint32_t> mask, TokenId token) {
        return (mask[std::size_t(token) / 32U] >> (unsigned(token) % 32U) & 1U) != 0U;
    }

    [[nodiscard]] bool admits(Session& session, TokenId token) const {
        std::vector<std::uint32_t> mask(words_);
        return session.grammar_masks({}, mask) == 0U && admits(mask, token);
    }

    static void publish(Transcript& out, auto&& deltas) {
        for (const auto& delta : deltas) {
            (delta.channel == OutputChannel::Reasoning ? out.reasoning : out.content) += delta.text;
        }
    }

    // The tokens in rounds of `width`, the first of a round being the last draft's successor.
    [[nodiscard]] Transcript feed(Session& session, std::span<const TokenId> tokens,
                                  std::size_t width, std::uint32_t limit = 4096) const {
        Transcript out;
        for (std::size_t begin = 0; begin < tokens.size() && !out.finish;) {
            const std::uint32_t left = session.model_token_budget_remaining(limit);
            if (left == 0U) {
                const auto pending = session.pending_control_tokens();
                const std::vector<TokenId> control(pending.begin(), pending.end());
                std::vector<std::uint32_t> masks(words_ * control.size());
                (void)session.grammar_masks(std::span(control).first(control.size() - 1U), masks);
                for (std::size_t i = 0; i < control.size(); ++i) {
                    check_(admits(std::span(masks).subspan(i * words_, words_), control[i]),
                           "the grammar refuses the thinking control");
                }
                const auto decision = session.preview_control(control, limit);
                publish(out, session.commit_preview());
                limit -= decision.accepted_tokens;
                continue;
            }
            const auto round =
                tokens.subspan(begin, std::min({width, tokens.size() - begin, std::size_t(left)}));
            std::vector<std::uint32_t> masks(words_ * round.size());
            const std::uint32_t dead = session.grammar_masks(round.first(round.size() - 1U), masks);
            for (std::size_t i = 0; i < round.size(); ++i) {
                if ((dead >> i & 1U) != 0U ||
                    !admits(std::span(masks).subspan(i * words_, words_), round[i])) {
                    out.refused = begin + i;
                    return out;
                }
            }
            const auto decision = session.preview_model(round, limit, FinishReason::OutputLimit);
            publish(out, session.commit_preview());
            begin += decision.accepted_tokens;
            limit -= decision.accepted_tokens;
            if (decision.finished()) { out.finish = decision.finish_reason; }
        }
        return out;
    }

    [[nodiscard]] Session
    session(const Prompt& prompt, ninfer::ThinkingControlOptions thinking = {},
            OutputConstraint constraint = OutputConstraint::json_schema(kSchema)) const {
        return frontend_.make_output_session(prompt, {}, {}, thinking, constraint);
    }

    void expect(const Transcript& out, const std::string& reasoning, const std::string& content,
                const std::string& what) const {
        check_(!out.refused, what + ": token " + std::to_string(out.refused.value_or(0)) +
                                 " of the turn refused");
        check_(out.finish == FinishReason::StopToken, what + ": the turn did not end at its stop");
        check_(out.reasoning == reasoning, what + ": reasoning is '" + out.reasoning + "'");
        check_(out.content == content, what + ": content is '" + out.content + "'");
    }

    void answers() const {
        const Prompt prompt     = prompt_(false);
        const std::string first = "The city is Zürich 😀.", second = "Four tags at most.";
        const std::string open = family_.reasoning_open + first + family_.reasoning_close;

        struct Case {
            std::string name, turn, reasoning;
        };

        std::vector<Case> cases{{"reasoned", open + family_.content_after, first},
                                {"direct", family_.content_open, ""}};
        if (!family_.reasoning_again.empty()) {
            cases.push_back({"reasoned twice",
                             open + family_.reasoning_again + second + family_.reasoning_close +
                                 family_.content_after,
                             first + second});
        }
        for (const Case& item : cases) {
            std::vector<TokenId> turn = ids(item.turn + kAnswer + family_.content_close);
            turn.push_back(family_.eos);
            for (const std::size_t width : {1U, 2U, 7U, 16U}) {
                Session own = session(prompt);
                check_(own.constrained(), "the session is not constrained");
                expect(feed(own, turn, width), item.reasoning, kAnswer,
                       item.name + " in rounds of " + std::to_string(width));
            }
        }
        // The stop is legal nowhere but at the end, and nothing else is there.
        Session own           = session(prompt);
        const auto whole      = ids(open + family_.content_after + kAnswer + family_.content_close);
        std::size_t stop_seen = 0;
        for (const TokenId token : whole) {
            stop_seen += admits(own, family_.eos) ? 1U : 0U;
            check_(!feed(own, {&token, 1}, 1).refused, "the turn is refused token by token");
        }
        check_(stop_seen == 0U, "the stop token is legal inside the turn");
        std::vector<std::uint32_t> mask(words_);
        check_(own.grammar_masks({}, mask) == 0U && admits(mask, family_.eos),
               "the stop token is not legal at the end of the turn");
        check_(!admits(mask, ids("x").front()) && !admits(mask, ids(family_.reasoning_close)[0]),
               "text or a new message is legal after the answer");
    }

    // A text that spells a control token is text in both channels; the token itself is legal in
    // neither, but for the one that ends the reasoning.
    void text_that_spells_control_tokens() const {
        const Prompt prompt = prompt_(false);
        std::string spelled = "a" + family_.opening_as_text;
        for (const auto& mark : family_.marks) { spelled += " " + mark.first + " b"; }
        const std::string answer  = R"({"city":")" + spelled + R"(","count":1,"tags":[]})";
        std::vector<TokenId> turn = ids(family_.reasoning_open);
        append(turn, plain(spelled));
        append(turn, ids(family_.reasoning_close + family_.content_after));
        append(turn, plain(answer));
        append(turn, ids(family_.content_close));
        turn.push_back(family_.eos);
        for (const std::size_t width : {1U, 7U}) {
            Session own = session(prompt);
            expect(feed(own, turn, width), spelled, answer, "spelled control tokens");
        }
        Session own   = session(prompt);
        const auto in = ids(family_.content_open + R"({"city":"a)");
        check_(!feed(own, in, 1).refused, "the answer's string is refused");
        for (const auto& mark : family_.marks) {
            check_(!admits(own, mark.second),
                   "control token " + mark.first + " is legal in the answer");
        }
    }

    void refused_tokens() const {
        const Prompt prompt = prompt_(false);
        for (const std::string& opening : family_.foreign) {
            Session own = session(prompt);
            check_(feed(own, ids(opening), 1).refused.has_value(),
                   "the message " + opening + " is legal");
        }
        if (family_.reasoning_again.empty()) {
            Session own = session(prompt);
            check_(!feed(own, ids(family_.reasoning_open + "a" + family_.reasoning_close), 1)
                           .refused &&
                       !admits(own, ids(family_.reasoning_open).front()),
                   "a second reasoning is legal");
        }
        Session strict = session(prompt);
        check_(!feed(strict, ids(family_.content_open + R"({"city":)"), 1).refused,
               "the answer's start is refused");
        std::vector<std::uint32_t> before(words_), after(words_);
        (void)strict.grammar_masks({}, before);
        const TokenId wrong = ids("x").front();
        check_(!admits(before, wrong), "a value that is no string is legal");
        bool violation = false;
        try {
            (void)strict.preview_model({&wrong, 1}, 64, FinishReason::OutputLimit);
        } catch (const ninfer::runtime::ConstraintViolation&) { violation = true; }
        strict.discard_preview();
        (void)strict.grammar_masks({}, after);
        check_(violation && before == after,
               "a refused token is not reported, or moved the matcher");
        const TokenId quote = ids("\"").front();
        (void)strict.preview_model({&quote, 1}, 64, FinishReason::OutputLimit);
        strict.discard_preview();
        (void)strict.grammar_masks({}, after);
        check_(before == after, "a discarded preview moved the matcher");
    }

    // A thinking budget may cut the turn anywhere before the answer: in the message's opening,
    // inside a character.
    void budgets() const {
        const Prompt prompt = prompt_(false);
        const auto opening  = ids(family_.reasoning_open);
        auto reasoning      = opening;
        append(reasoning, plain("Zürich 😀 and more"));
        const auto answer      = ids(kAnswer + family_.content_close);
        const std::size_t from = family_.budget_counts_opening ? 0U : opening.size();
        for (std::uint32_t budget = 1; from + budget < reasoning.size(); ++budget) {
            Session own     = session(prompt, {.budget = budget});
            const auto what = "thinking budget " + std::to_string(budget);
            Transcript cut  = feed(own, std::span(reasoning).first(from + budget), 3);
            check_(!cut.refused, what + ": the reasoning is refused");
            std::vector<TokenId> rest = answer;
            rest.push_back(family_.eos);
            const Transcript out = feed(own, rest, 3);
            check_(!out.refused && out.content == kAnswer && out.finish == FinishReason::StopToken,
                   what + ": the answer is '" + out.content + "'");
            check_(own.thinking_stats().applied &&
                       own.thinking_stats().model_thinking_tokens == budget,
                   what + ": not applied after its tokens");
        }
    }

    // The budget ends on the close of an opening that the model abandoned.
    void budget_after_abandoned_opening() const {
        if (!family_.budget_counts_opening) { return; }
        const Prompt prompt         = prompt_(false);
        std::vector<TokenId> thrown = {ids(family_.reasoning_open).front()};
        append(thrown, ids(family_.reasoning_close));
        Session own = session(prompt, {.budget = static_cast<std::uint32_t>(thrown.size())});
        check_(!feed(own, thrown, 1).refused, "an abandoned opening is refused");
        std::vector<TokenId> rest = ids(kAnswer + family_.content_close);
        rest.push_back(family_.eos);
        const Transcript out = feed(own, rest, 3);
        check_(!out.refused && out.content == kAnswer && out.finish == FinishReason::StopToken,
               "budget after an abandoned opening: the answer is '" + out.content + "'");
    }

    void rejections() const {
        const auto refusal = [&](auto&& call) -> std::optional<RequestErrorKind> {
            try {
                (void)call();
            } catch (const RequestError& error) { return error.kind(); }
            return std::nullopt;
        };
        const Prompt prompt = prompt_(false), tools = prompt_(true);
        const auto json     = OutputConstraint::json_object();
        const auto combined = RequestErrorKind::UnsupportedOutputCombination;
        check_(!refusal([&] { return frontend_.make_output_session(prompt, {}, {}, {}, json); }),
               "json_object refused");
        check_(refusal([&] { return frontend_.make_output_session(tools, {}, {}, {}, json); }) ==
                   combined,
               "a constraint with active tools is accepted");
        ninfer::StopPolicy stop;
        stop.strings.push_back({.text = "STOP"});
        check_(refusal([&] { return frontend_.make_output_session(prompt, stop, {}, {}, json); }) ==
                   combined,
               "a constraint with a stop string is accepted");
        check_(refusal([&] {
                   return frontend_.make_output_session(prompt, {}, {.raw = true}, {}, json);
               }) == combined,
               "a constraint on raw output is accepted");
        const auto kind = [&](OutputConstraint constraint) {
            return refusal([&] { return session(prompt, {}, std::move(constraint)); });
        };
        check_(kind(OutputConstraint::regex("(")) == RequestErrorKind::InvalidRegex, "bad regex");
        check_(kind(OutputConstraint::grammar("root ::= missing")) ==
                   RequestErrorKind::InvalidGrammar,
               "bad grammar");
        check_(kind(OutputConstraint::regex("[^\\s\\S]")) == RequestErrorKind::InvalidRegex,
               "a regex without any text is accepted");
        check_(!kind(OutputConstraint::regex("")), "the empty answer is refused");
        check_(kind(OutputConstraint::json_schema(R"({"type":"string","format":"email"})")) ==
                   RequestErrorKind::UnsupportedJsonSchema,
               "unsupported schema keyword");
    }

    // Without messages the output is the content alone.
    void token_prompt() const {
        const Prompt prompt = frontend_.prepare_tokens(ids("Say yes or no:"));
        Session own         = session(prompt, {}, OutputConstraint::choice({"yes", "no"}));
        for (const auto& mark : family_.marks) {
            check_(!admits(own, mark.second),
                   "control token " + mark.first + " is legal after a token prompt");
        }
        Transcript out = feed(own, ids("yes"), 1);
        check_(!out.refused && admits(own, family_.eos), "a token prompt's answer is refused");
        const Transcript end = feed(own, {&family_.eos, 1}, 1);
        check_(out.content + end.content == "yes" && end.finish == FinishReason::StopToken,
               "a token prompt's answer is '" + out.content + end.content + "'");
    }

    const std::string kAnswer = R"({"city":"Zürich 😀","count":42,"tags":["a\"b","</think>"]})";

    const Frontend& frontend_;
    Family family_;
    std::size_t words_;
    std::function<Prompt(bool)> prompt_;
    std::function<void(bool, const std::string&)> check_;
};

} // namespace constrained_output
