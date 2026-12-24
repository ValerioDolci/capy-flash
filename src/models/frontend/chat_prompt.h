#pragma once

#include "models/frontend/prompt_checks.h"
#include "models/vision/media_preparation.h"
#include "models/vision/prompt_media.h"
#include "ninfer/types.h"

#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models {

// What a chat frontend (chat_frontend.h) hands to the family's Program and output session. A family
// derives its PreparedPromptData from it and adds what only it reads, as the prompt's layout.
struct ChatPromptData {
    struct Identity {
        // False for raw token prompts that must not seed or match reusable prefixes.
        bool reusable = true;
    };

    struct Preparation {
        double seconds          = 0.0;
        double tokenize_seconds = 0.0;
        vision::MediaStats media;
    };

    std::vector<TokenId> token_ids;
    // The prompt's images in prompt order and one payload per image.
    std::vector<vision::Item> vision_items;
    std::vector<std::shared_ptr<const vision::Payload>> media_payloads;
    Identity identity;
    ContextCacheHints context_cache;
    // Tool names declared but removed for this turn: calls naming them stay text.
    std::vector<std::string> filtered_out_tool_names;
    // Continuation: the tokens appended after the chat prompt, replayed into the output session so
    // decoding resumes in the message they leave open.
    std::vector<TokenId> resume_tokens;
    // A chat prompt: the model opens its turn with a reasoning message at every effort (the effort
    // only sets its length), so the Engine treats the turn as thinking.
    bool starts_in_reasoning = false;
    bool has_active_tools    = false;
    bool continuation        = false;
    Preparation prepare;
};

template <class Data>
class ChatPromptAccess;

// A prepared prompt as the Engine holds it: opaque but for its summary and its tokens.
template <class Data>
class ChatPrompt {
public:
    ChatPrompt() noexcept = default;

    [[nodiscard]] PromptSummary summary() const {
        if (data_ == nullptr) { throw std::logic_error("prepared prompt is empty"); }
        return PromptSummary{.starts_in_reasoning = data_->starts_in_reasoning,
                             .prompt_tokens       = checked_token_count(data_->token_ids.size()),
                             .has_media           = !data_->vision_items.empty()};
    }

    [[nodiscard]] PromptPreparationStats preparation_stats() const noexcept {
        if (data_ == nullptr) { return {}; }
        PromptPreparationStats stats = vision::preparation_stats(data_->prepare.media);
        stats.seconds                = data_->prepare.seconds;
        stats.tokenize_seconds       = data_->prepare.tokenize_seconds;
        return stats;
    }

    [[nodiscard]] std::span<const TokenId> token_ids() const noexcept {
        return data_ != nullptr ? std::span<const TokenId>(data_->token_ids)
                                : std::span<const TokenId>{};
    }

    [[nodiscard]] explicit operator bool() const noexcept { return data_ != nullptr; }

private:
    explicit ChatPrompt(std::unique_ptr<Data> data) noexcept : data_(std::move(data)) {}

    std::unique_ptr<Data> data_;

    friend class ChatPromptAccess<Data>;
};

// The prompt's data, for the frontend that makes it and the Program that runs it.
template <class Data>
class ChatPromptAccess {
public:
    [[nodiscard]] static const Data& view(const ChatPrompt<Data>& prompt) {
        if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
        return *prompt.data_;
    }

    [[nodiscard]] static Data& edit(ChatPrompt<Data>& prompt) {
        if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
        return *prompt.data_;
    }

    [[nodiscard]] static ChatPrompt<Data> make(Data&& data) {
        return ChatPrompt<Data>(std::make_unique<Data>(std::move(data)));
    }
};

} // namespace ninfer::models
