#include "models/vision/media_preparation.h"

#include "models/vision/sha256.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <limits>
#include <string_view>
#include <utility>

namespace ninfer::models::vision {
namespace {

using Clock = std::chrono::steady_clock;

[[noreturn]] void throw_decode_error(const media::decode::Error& error) {
    switch (error.kind()) {
    case media::decode::ErrorKind::BudgetExceeded:
        throw MediaError(MediaErrorKind::BudgetExceeded, error.what());
    case media::decode::ErrorKind::InvalidInput:
        throw MediaError(MediaErrorKind::InvalidMedia, error.what());
    }
    throw std::logic_error("unknown media decode error kind");
}

std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b, std::string_view label) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw std::invalid_argument(std::string(label) + " overflow");
    }
    return a * b;
}

std::uint64_t patches_per_token(const MediaGeometry& geometry) {
    return std::uint64_t{geometry.merge} * geometry.merge;
}

void add_budget(MediaStats& stats, const Item& item, const MediaGeometry& geometry) {
    const std::uint64_t spatial = checked_mul(static_cast<std::uint64_t>(item.grid.height),
                                              item.grid.width, "vision spatial grid");
    const std::uint64_t patches =
        checked_mul(static_cast<std::uint64_t>(item.grid.temporal), spatial, "vision raw patches");
    stats.raw_patches += patches;
    stats.vision_tokens += patches / patches_per_token(geometry);
    stats.attention_pairs += checked_mul(static_cast<std::uint64_t>(item.grid.temporal),
                                         checked_mul(spatial, spatial, "vision attention pairs"),
                                         "vision attention pairs");
}

void check_item_budget(const MediaStats& stats, const MediaGeometry& geometry,
                       const MediaLimits& limits) {
    if (stats.raw_patches > limits.item_tokens * patches_per_token(geometry)) {
        throw MediaError(MediaErrorKind::BudgetExceeded,
                         "single media item raw patches exceed Vision execution capacity");
    }
    if (stats.vision_tokens > limits.item_tokens) {
        throw MediaError(MediaErrorKind::BudgetExceeded,
                         "single media item tokens exceed Vision execution capacity");
    }
}

void check_prompt_budget(const MediaStats& stats, const MediaGeometry& geometry,
                         const MediaLimits& limits) {
    const auto over = [&](std::string_view what) {
        return MediaError(MediaErrorKind::BudgetExceeded,
                          std::string(what) + ": the media of the prompt take " +
                              std::to_string(stats.vision_tokens) + " merged tokens (" +
                              std::to_string(stats.raw_patches) + " raw patches), above " +
                              std::to_string(limits.prompt_tokens) +
                              " for all media of one prompt (--max-prompt-vision-tokens, or "
                              "--max-context when smaller)");
    };
    if (stats.raw_patches > limits.prompt_tokens * patches_per_token(geometry)) {
        throw over("vision raw patches exceed processor budget");
    }
    if (stats.vision_tokens > limits.prompt_tokens) {
        throw over("vision tokens exceed processor budget");
    }
}

// Checks `item` against the ceiling of one item, then adds it to `prompt` and checks the prompt's.
void charge(MediaStats& prompt, const Item& item, const MediaGeometry& geometry,
            const MediaLimits& limits) {
    MediaStats item_stats;
    add_budget(item_stats, item, geometry);
    check_item_budget(item_stats, geometry, limits);
    add_budget(prompt, item, geometry);
    check_prompt_budget(prompt, geometry, limits);
}

} // namespace

void throw_request_error(const MediaError& error) {
    switch (error.kind()) {
    case MediaErrorKind::BudgetExceeded:
        throw RequestError(RequestErrorKind::MediaBudgetExceeded, error.what());
    case MediaErrorKind::ContextLengthExceeded:
        throw RequestError(RequestErrorKind::ContextLengthExceeded, error.what());
    case MediaErrorKind::InvalidMedia:
        throw RequestError(RequestErrorKind::InvalidMedia, error.what());
    }
    throw std::logic_error("unknown media error kind");
}

void MediaPreparation::claim(const Item& item) {
    std::lock_guard lock(mutex_);
    charge(claimed_, item, geometry_, limits_);
}

std::shared_ptr<Payload> MediaPreparation::allocate_payload(std::size_t elements) const {
    return cache_.allocate_payload(elements, control_);
}

void check_media_inputs(std::span<const MediaInput> inputs, const MediaLimits& limits) {
    if (std::cmp_greater(inputs.size(), limits.prompt_tokens)) {
        throw MediaError(MediaErrorKind::BudgetExceeded,
                         "minimum Vision grids exceed processor extent budget: " +
                             std::to_string(inputs.size()) +
                             " media items take at least one merged token each, above " +
                             std::to_string(limits.prompt_tokens) +
                             " for all media of one prompt (--max-prompt-vision-tokens, or "
                             "--max-context when smaller)");
    }
    std::size_t remaining = limits.decode.max_bytes;
    for (const MediaInput& input : inputs) {
        if (input.bytes->size() > remaining) {
            throw MediaError(MediaErrorKind::BudgetExceeded,
                             "request media bytes exceed processor budget");
        }
        remaining -= input.bytes->size();
    }
}

std::vector<Item> inspect_media(std::span<const MediaInput> inputs, const MediaGeometry& geometry,
                                const MediaLimits& limits, const MediaFamily& family,
                                MediaPreprocessCache& cache, const PreparationControl& control) {
    const MediaPreparationPermit request_permit = cache.acquire_request(control);
    media::decode::Policy policy                = limits.decode;
    policy.checkpoint = [&control] { check_preparation_control(control); };
    std::vector<Item> items;
    items.reserve(inputs.size());
    MediaStats stats;
    try {
        for (const MediaInput& input : inputs) {
            check_preparation_control(control);
            family.admit(input, policy);
            Item item = family.inspect(input, policy);
            charge(stats, item, geometry, limits);
            items.push_back(std::move(item));
        }
    } catch (const media::decode::Error& error) { throw_decode_error(error); }
    return items;
}

PreparedMediaSet prepare_media(std::span<const MediaInput> inputs, const MediaGeometry& geometry,
                               const MediaLimits& limits, const MediaFamily& family,
                               MediaPreprocessCache& cache, const PreparationControl& control) {
    PreparedMediaSet out;
    MediaStats& stats = out.stats;
    stats.media_items = inputs.size();
    for (const MediaInput& input : inputs) { stats.media_bytes += input.bytes->size(); }
    MediaPreparationPermit request_permit = cache.acquire_request(control);
    std::atomic<bool> stop_preparation{false};
    const PreparationControl worker_control{
        .deadline     = control.deadline,
        .cancellation = CancellationView(
            [&stop_preparation] { return stop_preparation.load(std::memory_order_relaxed); }),
    };
    media::decode::Policy policy = limits.decode;
    policy.checkpoint            = [&worker_control] { check_preparation_control(worker_control); };
    try {
        for (const MediaInput& input : inputs) { family.admit(input, policy); }
    } catch (const media::decode::Error& error) { throw_decode_error(error); }
    out.items.reserve(inputs.size());

    std::vector<PendingMedia> pending_items;
    pending_items.reserve(inputs.size());
    MediaPreparation preparation(geometry, limits, policy, cache, worker_control);
    std::exception_ptr preparation_error;
    const auto media_phase_started = Clock::now();
    for (const MediaInput& input : inputs) {
        try {
            check_preparation_control(control);
            const Sha256Digest digest =
                sha256(*input.bytes, [&control] { check_preparation_control(control); });
            const MediaCacheKey key{.digest = digest, .modality = input.modality};
            PendingMedia pending =
                cache.begin_prepare(key, worker_control, [&family, input, digest, &preparation]() {
                    PreparedMedia built       = family.prepare(input, preparation);
                    built.item.content_digest = digest;
                    return built;
                });
            pending_items.push_back(std::move(pending));
        } catch (...) {
            preparation_error = std::current_exception();
            stop_preparation.store(true, std::memory_order_relaxed);
            break;
        }
    }
    MediaCacheRequestStats cache_stats;
    std::size_t patch_cursor = 0;
    for (PendingMedia& pending : pending_items) {
        PreparedMedia media;
        try {
            media = cache.await(pending, preparation_error ? PreparationControl{} : control,
                                cache_stats);
        } catch (...) {
            if (!preparation_error) {
                preparation_error = std::current_exception();
                stop_preparation.store(true, std::memory_order_relaxed);
            }
            MediaCacheRequestStats discarded;
            try {
                (void)cache.await(pending, {}, discarded);
            } catch (...) {}
            continue;
        }
        if (preparation_error) { continue; }
        if (!media.payload || media.payload->patch_elements % geometry.patch_features != 0) {
            preparation_error = std::make_exception_ptr(
                std::logic_error("preprocessed patch buffer is not row aligned"));
            stop_preparation.store(true, std::memory_order_relaxed);
            continue;
        }
        Item item        = media.item;
        item.patch_begin = patch_cursor;
        item.patch_count = media.payload->patch_elements / geometry.patch_features;
        patch_cursor += item.patch_count;
        try {
            charge(stats, item, geometry, limits);
        } catch (...) {
            preparation_error = std::current_exception();
            stop_preparation.store(true, std::memory_order_relaxed);
            continue;
        }
        stats.patch_bytes += media.payload->patch_elements * sizeof(std::uint16_t);
        out.items.push_back(std::move(item));
        out.payloads.push_back(std::move(media.payload));
    }
    for (const MediaInput& input : inputs) { std::vector<std::uint8_t>().swap(*input.bytes); }
    if (preparation_error) {
        try {
            std::rethrow_exception(preparation_error);
        } catch (const media::decode::Error& error) { throw_decode_error(error); }
    }
    if (patch_cursor != stats.raw_patches || out.payloads.size() != out.items.size()) {
        throw std::logic_error("preprocessed patch count does not match processor budget");
    }
    stats.media_preprocess_seconds =
        std::chrono::duration<double>(Clock::now() - media_phase_started).count();
    request_permit.reset();

    stats.media_cache_hits              = cache_stats.hits;
    stats.media_cache_misses            = cache_stats.misses;
    stats.media_singleflight_waits      = cache_stats.singleflight_waits;
    stats.built_patch_bytes             = cache_stats.built_patch_bytes;
    stats.reused_patch_bytes            = cache_stats.reused_patch_bytes;
    stats.media_preprocess_work_seconds = cache_stats.build_seconds;
    return out;
}

std::vector<MediaInput> message_media(std::vector<ChatMessage>& messages,
                                      std::span<const ChatRole> roles, std::string_view model,
                                      const MediaLimits* limits) {
    std::vector<MediaInput> inputs;
    for (ChatMessage& message : messages) {
        for (MessagePart& part : message.parts) {
            if (part.kind != MessagePartKind::Media) { continue; }
            if (limits == nullptr) {
                throw std::invalid_argument("Vision is disabled for this Engine");
            }
            if (std::find(roles.begin(), roles.end(), message.role) == roles.end()) {
                const bool tool =
                    std::find(roles.begin(), roles.end(), ChatRole::Tool) != roles.end();
                throw std::invalid_argument(std::string(model) + " takes images in user " +
                                            (tool ? "and tool " : "") + "messages only");
            }
            inputs.push_back(MediaInput{
                .modality = part.media.kind == MediaKind::Image ? Modality::Image : Modality::Video,
                .bytes    = &part.media.bytes,
                .resize_policy = part.media.image_resize_policy,
            });
        }
    }
    if (!inputs.empty()) {
        try {
            check_media_inputs(inputs, *limits);
        } catch (const MediaError& error) { throw_request_error(error); }
    }
    return inputs;
}

std::vector<TokenId> expand_images(std::span<const TokenId> ids, TokenId placeholder,
                                   std::span<Item> items, const MediaGeometry& geometry,
                                   std::optional<TokenId> open, std::optional<TokenId> close) {
    const auto placeholders = std::count(ids.begin(), ids.end(), placeholder);
    if (std::cmp_not_equal(placeholders, items.size())) {
        throw std::invalid_argument("the chat template renders " + std::to_string(placeholders) +
                                    " image placeholders for " + std::to_string(items.size()) +
                                    " images");
    }
    const auto merged_tokens = [&](const Item& item) {
        return static_cast<std::size_t>(item.grid.temporal) * item.grid.height * item.grid.width /
               patches_per_token(geometry);
    };
    std::size_t total = ids.size() + items.size() * ((open ? 1 : 0) + (close ? 1 : 0));
    for (const Item& item : items) { total += merged_tokens(item) - 1; }
    std::vector<TokenId> out;
    out.reserve(total);
    std::size_t next = 0;
    for (const TokenId id : ids) {
        if (id != placeholder) {
            out.push_back(id);
            continue;
        }
        Item& item              = items[next++];
        const std::size_t count = merged_tokens(item);
        if (open) { out.push_back(*open); }
        item.token_spans = {{.begin = out.size(), .count = count}};
        out.insert(out.end(), count, placeholder);
        if (close) { out.push_back(*close); }
    }
    return out;
}

PromptPreparationStats preparation_stats(const MediaStats& media) noexcept {
    return PromptPreparationStats{
        .media_preprocess_seconds      = media.media_preprocess_seconds,
        .media_preprocess_work_seconds = media.media_preprocess_work_seconds,
        .media_items                   = media.media_items,
        .media_bytes                   = media.media_bytes,
        .raw_patches                   = media.raw_patches,
        .vision_tokens                 = media.vision_tokens,
        .patch_bytes                   = media.patch_bytes,
        .media_cache_hits              = media.media_cache_hits,
        .media_cache_misses            = media.media_cache_misses,
        .media_singleflight_waits      = media.media_singleflight_waits,
        .built_patch_bytes             = media.built_patch_bytes,
        .reused_patch_bytes            = media.reused_patch_bytes,
    };
}

std::size_t require_live_capacity(const MediaGeometry& geometry, std::uint64_t prompt_tokens,
                                  std::size_t media_live_bytes) {
    const std::uint64_t minimum_live = prompt_tokens * patches_per_token(geometry) *
                                       geometry.patch_features * sizeof(std::uint16_t);
    if (minimum_live > media_live_bytes) {
        constexpr std::uint64_t kMiB = 1ULL << 20;
        throw std::invalid_argument(
            "the prepared Vision patches of one prompt at " + std::to_string(prompt_tokens) +
            " merged tokens (--max-prompt-vision-tokens) need " +
            std::to_string((minimum_live + kMiB - 1) / kMiB) +
            " MiB of live media memory, above the " + std::to_string(media_live_bytes / kMiB) +
            " MiB of --media-live-mib");
    }
    return static_cast<std::size_t>(minimum_live);
}

} // namespace ninfer::models::vision
