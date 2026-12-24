#pragma once

#include "models/frontend/chat_context.h"
#include "models/frontend/chat_frontend.h"
#include "models/frontend/chat_prompt.h"
#include "models/frontend/prompt_checks.h"
#include "models/output_constraint.h"
#include "models/vision/media_cache.h"
#include "models/vision/media_preparation.h"
#include "text/grammar.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// The definitions of the chat frontend. Only the family's source that instantiates it
// (frontend/frontend.cpp) includes this file:
//
//   template class ninfer::models::ChatFrontend<PreparedPromptData, frontend::Turn,
//                                               frontend::Dialect>;
namespace ninfer::models {

// What a family writes of its frontend. The Dialect is made at startup, from the loaded tokenizer,
// and throws std::invalid_argument on files it cannot serve.
template <class D, class Data, class Turn>
concept ChatDialect =
    std::constructible_from<D, std::shared_ptr<const typename D::Tokenizer>, ChatTemplateSource,
                            const ChatFrontendResources&, bool> &&
    requires(const D& dialect, const typename D::Tokenizer& tokenizer,
             const ChatFrontendResources& resources, const PromptInput& input, Data& data,
             const Data& prompt, std::span<const TokenId> ids, std::span<vision::Item> items,
             const StopPolicy& policy, std::uint64_t tokens, bool flag) {
        // The model, in the refusal of what its prompts cannot hold.
        { D::kName } -> std::convertible_to<std::string_view>;
        // The model's own way out of its reasoning into the answer, written when the thinking
        // budget is spent, and the part of it that ends the reasoning.
        { D::kThinkingControl } -> std::convertible_to<std::string_view>;
        { D::kThinkingClose } -> std::convertible_to<std::string_view>;
        // The error of a tokenizer that does not encode kThinkingControl as it must.
        { D::kThinkingControlError } -> std::convertible_to<const char*>;
        // An image's grid, and the merged tokens of one image without --max-vision-tokens and at
        // most.
        { D::kMedia } -> std::convertible_to<vision::MediaGeometry>;
        { D::kDefaultItemTokens } -> std::convertible_to<std::uint32_t>;
        { D::kMaximumItemTokens } -> std::convertible_to<std::uint32_t>;
        {
            D::load_tokenizer(resources)
        } -> std::same_as<std::shared_ptr<const typename D::Tokenizer>>;
        { D::sampling(std::string_view()) } -> std::same_as<ModelSamplingDefaults>;
        { D::media_family(tokens) } -> std::same_as<vision::MediaFamily>;
        // The answer of a chat prompt to a structured output, over the control tokens that delimit
        // its messages (text::control_spelling).
        { D::answer_frame() } -> std::same_as<text::TurnFrame>;
        { std::span<const TokenId>(D::answer_controls(tokenizer)) };

        { dialect.is_thinking_control(ids) } -> std::same_as<bool>;
        { dialect.render(input) } -> std::same_as<RenderedChat>;
        // `ids` with every image placeholder replaced by the rows of its item.
        { dialect.expand(ids, items) } -> std::same_as<std::vector<TokenId>>;
        // Fills what Data adds to ChatPromptData from the prompt's tokens and its request.
        { dialect.describe(data, input) } -> std::same_as<void>;
        // The turn that follows `prompt`: `flag`s are whether it opens in the reasoning and
        // whether a grammar constrains it.
        { dialect.turn(prompt, policy, flag, flag) } -> std::same_as<Turn>;
    };

template <class Data, class Turn, class Dialect>
class ChatFrontend<Data, Turn, Dialect>::Impl {
    static_assert(ChatDialect<Dialect, Data, Turn>);

public:
    using Tokenizer = typename Dialect::Tokenizer;

    Impl(const ChatFrontendResources& resources, const ChatFrontendOptions& options)
        : tokenizer(Dialect::load_tokenizer(resources)),
          dialect(tokenizer, chat_template_source(resources, options), resources,
                  options.vision_enabled),
          sampling(Dialect::sampling(resources.generation_config_json)),
          max_context(options.max_context) {
        if (options.max_context == 0) {
            throw std::invalid_argument("frontend max_context must be nonzero");
        }
        for (const int token : tokenizer->default_stop_token_ids()) {
            if (!tokenizer->is_valid_token(token)) {
                throw std::invalid_argument(
                    "generation_config.json contains a stop token outside the vocabulary");
            }
            defaults.token_ids.push_back(token);
        }
        auto control = tokenizer->encode(Dialect::kThinkingControl);
        if (!dialect.is_thinking_control(control) ||
            std::ranges::any_of(control, [&](TokenId token) {
                return std::ranges::find(defaults.token_ids, token) != defaults.token_ids.end();
            })) {
            throw std::invalid_argument(Dialect::kThinkingControlError);
        }
        thinking_control = std::make_shared<const std::vector<TokenId>>(std::move(control));
        constraints      = std::make_shared<const ConstraintCompiler>(
            [tokenizer = tokenizer] {
                return constraint_vocabulary(*tokenizer, {}, Dialect::answer_controls(*tokenizer));
            },
            defaults.token_ids, options.constraint_limits);
        const std::uint32_t item_tokens =
            options.max_item_vision_tokens.value_or(Dialect::kDefaultItemTokens);
        if (item_tokens == 0 || item_tokens > kMaximumMaxVisionTokens ||
            options.max_prompt_vision_tokens == 0) {
            throw std::invalid_argument("frontend Vision token ceilings are out of range");
        }
        if (!options.vision_enabled) { return; }
        // Like the text, the images of one prompt cannot take more than the context.
        media_limits = {
            .decode        = {.max_bytes = kMaximumPromptMediaBytes},
            .item_tokens   = std::min<std::uint32_t>(item_tokens, Dialect::kMaximumItemTokens),
            .prompt_tokens = std::min(options.max_prompt_vision_tokens, options.max_context),
        };
        media_family = Dialect::media_family(media_limits.item_tokens);
        media_cache  = std::make_shared<vision::MediaPreprocessCache>(
            options.media_cache_bytes, options.media_live_bytes, options.media_preprocess_threads,
            vision::require_live_capacity(Dialect::kMedia, media_limits.prompt_tokens,
                                           options.media_live_bytes));
    }

    // The images of `messages`, checked against the prompt's input limits.
    [[nodiscard]] std::vector<vision::MediaInput>
    media_inputs(std::vector<ChatMessage>& messages) const {
        static constexpr std::array kRoles{ChatRole::User, ChatRole::Tool};
        return vision::message_media(messages, kRoles, Dialect::kName,
                                     media_cache ? &media_limits : nullptr);
    }

    std::shared_ptr<const Tokenizer> tokenizer;
    Dialect dialect;
    StopPolicy defaults;
    ModelSamplingDefaults sampling;
    std::shared_ptr<const std::vector<TokenId>> thinking_control;
    // Structured output: built lazily on the first constrained request.
    std::shared_ptr<const ConstraintCompiler> constraints;
    std::uint32_t max_context = 0;
    // The images' preparation; no cache without Vision.
    vision::MediaLimits media_limits;
    vision::MediaFamily media_family;
    std::shared_ptr<vision::MediaPreprocessCache> media_cache;
};

template <class Data, class Turn, class Dialect>
ChatFrontend<Data, Turn, Dialect>::ChatFrontend(std::shared_ptr<const Impl> impl) noexcept
    : impl_(std::move(impl)) {}

template <class Data, class Turn, class Dialect>
ChatFrontend<Data, Turn, Dialect>::ChatFrontend(const ChatFrontend&) = default;

template <class Data, class Turn, class Dialect>
ChatFrontend<Data, Turn, Dialect>&
ChatFrontend<Data, Turn, Dialect>::operator=(const ChatFrontend&) = default;

template <class Data, class Turn, class Dialect>
ChatFrontend<Data, Turn, Dialect>::ChatFrontend(ChatFrontend&&) noexcept = default;

template <class Data, class Turn, class Dialect>
ChatFrontend<Data, Turn, Dialect>&
ChatFrontend<Data, Turn, Dialect>::operator=(ChatFrontend&&) noexcept = default;

template <class Data, class Turn, class Dialect>
ChatFrontend<Data, Turn, Dialect>::~ChatFrontend() = default;

template <class Data, class Turn, class Dialect>
ChatFrontend<Data, Turn, Dialect>
ChatFrontend<Data, Turn, Dialect>::load(const ChatFrontendResources& resources,
                                        const ChatFrontendOptions& options) {
    return ChatFrontend(std::make_shared<const Impl>(resources, options));
}

template <class Data, class Turn, class Dialect>
ChatPrompt<Data>
ChatFrontend<Data, Turn, Dialect>::prepare(PromptInput input,
                                           const PreparationControl& control) const {
    using Clock = std::chrono::steady_clock;
    vision::check_preparation_control(control);
    const auto start = Clock::now();
    Data result;
    const std::vector<vision::MediaInput> images = impl_->media_inputs(input.messages);
    const RenderedChat rendered                  = impl_->dialect.render(input);
    vision::check_preparation_control(control, "chat template");
    const auto tokenize_started = Clock::now();
    result.token_ids            = impl_->tokenizer->encode(
        rendered.text, {.max_tokens = std::size_t{impl_->max_context} + 1U},
        rendered.literal_spans);
    result.prepare.tokenize_seconds =
        std::chrono::duration<double>(Clock::now() - tokenize_started).count();
    vision::check_preparation_control(control, "tokenization");
    if (result.token_ids.size() > impl_->max_context) {
        // Tokenization stopped past the limit: count on, up to four times it, for the message.
        const std::size_t bound = std::size_t{impl_->max_context} * 4U;
        const std::size_t counted =
            impl_->tokenizer
                ->encode(rendered.text, {.max_tokens = bound + 1U}, rendered.literal_spans)
                .size();
        throw_context_length_exceeded(counted, impl_->max_context, counted > bound);
    }
    if (!images.empty()) {
        vision::PreparedMediaSet media;
        try {
            media = vision::prepare_media(images, Dialect::kMedia, impl_->media_limits,
                                          impl_->media_family, *impl_->media_cache, control);
        } catch (const vision::MediaError& error) { vision::throw_request_error(error); }
        result.token_ids = impl_->dialect.expand(result.token_ids, media.items);
        if (result.token_ids.size() > impl_->max_context) {
            throw_context_length_exceeded(result.token_ids.size(), impl_->max_context);
        }
        result.vision_items   = std::move(media.items);
        result.media_payloads = std::move(media.payloads);
        result.prepare.media  = media.stats;
    }
    impl_->dialect.describe(result, input);
    result.starts_in_reasoning     = true;
    result.has_active_tools        = !input.options.tool_jsons.empty();
    result.filtered_out_tool_names = std::move(input.options.filtered_out_tool_names);
    result.context_cache           = std::move(input.context_cache);
    result.prepare.seconds         = std::chrono::duration<double>(Clock::now() - start).count();
    return ChatPromptAccess<Data>::make(std::move(result));
}

template <class Data, class Turn, class Dialect>
std::uint32_t
ChatFrontend<Data, Turn, Dialect>::count_tokens(PromptInput input,
                                                const PreparationControl& control) const {
    vision::check_preparation_control(control);
    const std::vector<vision::MediaInput> images = impl_->media_inputs(input.messages);
    const RenderedChat rendered                  = impl_->dialect.render(input);
    std::vector<TokenId> ids = impl_->tokenizer->encode(rendered.text, {}, rendered.literal_spans);
    vision::check_preparation_control(control, "tokenization");
    if (!images.empty()) {
        std::vector<vision::Item> items;
        try {
            items = vision::inspect_media(images, Dialect::kMedia, impl_->media_limits,
                                          impl_->media_family, *impl_->media_cache, control);
        } catch (const vision::MediaError& error) { vision::throw_request_error(error); }
        ids = impl_->dialect.expand(ids, items);
    }
    return checked_token_count(ids.size());
}

template <class Data, class Turn, class Dialect>
ChatPrompt<Data>
ChatFrontend<Data, Turn, Dialect>::prepare_tokens(std::vector<TokenId> token_ids,
                                                  bool allow_prefix_identity) const {
    using Clock      = std::chrono::steady_clock;
    const auto start = Clock::now();
    if (token_ids.size() > impl_->max_context) {
        throw_context_length_exceeded(token_ids.size(), impl_->max_context);
    }
    check_vocabulary(*impl_->tokenizer, token_ids, "prompt");
    Data result;
    result.token_ids         = std::move(token_ids);
    result.identity.reusable = allow_prefix_identity;
    result.prepare.seconds   = std::chrono::duration<double>(Clock::now() - start).count();
    return ChatPromptAccess<Data>::make(std::move(result));
}

template <class Data, class Turn, class Dialect>
ChatPrompt<Data> ChatFrontend<Data, Turn, Dialect>::prepare_continuation(
    PromptInput input, std::span<const TokenId> appended, const PreparationControl& control) const {
    Prompt prompt = prepare(std::move(input), control);
    Data& data    = ChatPromptAccess<Data>::edit(prompt);
    if (appended.size() > impl_->max_context ||
        data.token_ids.size() > impl_->max_context - appended.size()) {
        throw_context_length_exceeded(appended.size() + data.token_ids.size(), impl_->max_context);
    }
    check_vocabulary(*impl_->tokenizer, appended, "continuation");
    data.token_ids.insert(data.token_ids.end(), appended.begin(), appended.end());
    data.resume_tokens.assign(appended.begin(), appended.end());
    // Decoding resumes after the appended reply: no longer at the start of the reasoning phase.
    data.starts_in_reasoning = false;
    data.continuation        = true;
    return prompt;
}

template <class Data, class Turn, class Dialect>
ReasoningGuardTokens ChatFrontend<Data, Turn, Dialect>::reasoning_guard_tokens() const {
    return ReasoningGuardTokens{.close_suffix   = *impl_->thinking_control,
                                .stop_token_ids = impl_->defaults.token_ids,
                                .think_close = impl_->tokenizer->encode(Dialect::kThinkingClose)};
}

template <class Data, class Turn, class Dialect>
std::vector<TokenId> ChatFrontend<Data, Turn, Dialect>::tokenize_text(std::string_view text) const {
    return impl_->tokenizer->encode(text);
}

template <class Data, class Turn, class Dialect>
std::string
ChatFrontend<Data, Turn, Dialect>::detokenize_text(std::span<const TokenId> token_ids) const {
    return impl_->tokenizer->decode(token_ids);
}

template <class Data, class Turn, class Dialect>
MediaCacheSummary ChatFrontend<Data, Turn, Dialect>::media_cache_summary() const {
    if (!impl_->media_cache) { return {}; }
    return vision::media_cache_summary(impl_->media_cache->stats());
}

template <class Data, class Turn, class Dialect>
OutputSession<Turn> ChatFrontend<Data, Turn, Dialect>::make_output_session(
    const Prompt& prompt, const StopPolicy& caller_stop, const OutputOptions& output,
    const ThinkingControlOptions& thinking, const std::optional<OutputConstraint>& constraint,
    const ToolChoice& tool_choice) const {
    const Data& data = ChatPromptAccess<Data>::view(prompt);
    validate_tool_choice(tool_choice);
    OutputMatcher matcher;
    if (constraint) {
        require_constrainable(data.has_active_tools, data.continuation, caller_stop, output);
        // A token prompt has no messages: its output is the content alone.
        matcher = OutputMatcher(impl_->constraints->compile(
            *constraint, data.starts_in_reasoning ? Dialect::answer_frame() : text::TurnFrame{}));
    }
    StopPolicy policy = merge_stop_policy(*impl_->tokenizer, caller_stop);
    if (output.raw) { policy.publish_stop_token = true; }
    Turn turn = impl_->dialect.turn(data, policy, data.starts_in_reasoning && !output.raw,
                                    constraint.has_value());
    return Session::begin({.tokenizer               = impl_->tokenizer,
                           .turn                    = std::move(turn),
                           .policy                  = std::move(policy),
                           .raw                     = output.raw,
                           .thinking_budget         = thinking.budget,
                           .thinking_control_tokens = impl_->thinking_control,
                           .resume_tokens           = data.resume_tokens,
                           .matcher                 = std::move(matcher)});
}

template <class Data, class Turn, class Dialect>
const StopPolicy& ChatFrontend<Data, Turn, Dialect>::default_stop_policy() const noexcept {
    return impl_->defaults;
}

template <class Data, class Turn, class Dialect>
const ModelSamplingDefaults& ChatFrontend<Data, Turn, Dialect>::sampling_defaults() const noexcept {
    return impl_->sampling;
}

} // namespace ninfer::models
