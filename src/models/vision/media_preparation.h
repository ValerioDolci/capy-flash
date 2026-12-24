#pragma once

// The preparation of the media of one prompt, shared by the families with a Vision tower: the
// request's input limits, the decoder policy, the prepared-media cache with its single-flight and
// parallel misses, the budgets of one item and of the prompt, and the statistics. The family
// decodes each item and writes its patch rows.

#include "media/decode/decode.h"
#include "models/vision/media_cache.h"
#include "models/vision/prompt_media.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::models::vision {

enum class MediaErrorKind {
    BudgetExceeded,
    ContextLengthExceeded,
    InvalidMedia,
};

// A request error of a prompt with media; the family's frontend reports it with
// throw_request_error.
class MediaError final : public std::runtime_error {
public:
    MediaError(MediaErrorKind kind, std::string message)
        : std::runtime_error(std::move(message)), kind_(kind) {}

    [[nodiscard]] MediaErrorKind kind() const noexcept { return kind_; }

private:
    MediaErrorKind kind_;
};

// `error` as the RequestError the Engine reports: MediaBudgetExceeded, ContextLengthExceeded or
// InvalidMedia.
[[noreturn]] void throw_request_error(const MediaError& error);

// One media part of a request: its modality, the request's owned encoded bytes (released by
// prepare_media once every item of the prompt is prepared) and the client's resize policy.
struct MediaInput {
    Modality modality                = Modality::Image;
    std::vector<std::uint8_t>* bytes = nullptr;
    ImageResizePolicy resize_policy  = ImageResizePolicy::Downsize;
};

// A family's patch geometry: `merge` x `merge` native patches make one merged token, which fills
// one prompt row, and one patch row holds `patch_features` BF16 values.
struct MediaGeometry {
    std::uint32_t merge        = 0;
    std::size_t patch_features = 0;
};

// The limits of the media of one prompt.
struct MediaLimits {
    // The decoder limits of one item; decode.max_bytes also bounds the encoded bytes of all media
    // of one prompt.
    media::decode::Policy decode;
    // Merged-token ceiling of one item (--max-vision-tokens).
    std::uint64_t item_tokens = 0;
    // Merged-token ceiling of all media of one prompt (--max-prompt-vision-tokens, or the context
    // when smaller).
    std::uint64_t prompt_tokens = 0;
};

struct MediaStats {
    std::size_t media_items              = 0;
    std::size_t media_bytes              = 0;
    std::uint64_t raw_patches            = 0;
    std::uint64_t vision_tokens          = 0;
    std::uint64_t attention_pairs        = 0; // Informational; not enforced against any budget.
    std::size_t patch_bytes              = 0;
    std::size_t media_cache_hits         = 0;
    std::size_t media_cache_misses       = 0;
    std::size_t media_singleflight_waits = 0;
    std::size_t built_patch_bytes        = 0;
    std::size_t reused_patch_bytes       = 0;
    double media_preprocess_seconds      = 0.0;
    double media_preprocess_work_seconds = 0.0;
};

// What the family's `prepare` receives for the items of one prompt, which run concurrently: the
// decoder policy and the preparation control of the request, the prompt's budget and the payload
// allocator.
class MediaPreparation {
public:
    MediaPreparation(const MediaGeometry& geometry, const MediaLimits& limits,
                     const media::decode::Policy& policy, MediaPreprocessCache& cache,
                     const PreparationControl& control) noexcept
        : geometry_(geometry), limits_(limits), policy_(policy), cache_(cache), control_(control) {}

    MediaPreparation(const MediaPreparation&)            = delete;
    MediaPreparation& operator=(const MediaPreparation&) = delete;

    [[nodiscard]] const media::decode::Policy& policy() const noexcept { return policy_; }

    [[nodiscard]] const PreparationControl& control() const noexcept { return control_; }

    // Charges `item` (its grid) to the ceiling of one item, then to the prompt's budget; throws
    // MediaError(BudgetExceeded) over either. Called before allocate_payload: an item over the
    // budget must not take live media memory that another item of the same prompt waits for.
    void claim(const Item& item);
    // A payload of `elements` BF16 values, charged to the cache's live media memory until its last
    // reference goes.
    [[nodiscard]] std::shared_ptr<Payload> allocate_payload(std::size_t elements) const;

private:
    const MediaGeometry& geometry_;
    const MediaLimits& limits_;
    const media::decode::Policy& policy_;
    MediaPreprocessCache& cache_;
    const PreparationControl& control_;
    std::mutex mutex_;
    MediaStats claimed_;
};

// A family's part of media preparation.
struct MediaFamily {
    // Refuses an input the client asked not to resize (ImageResizePolicy::RejectOversized) that
    // exceeds the family's native geometry. Called for every input before any is prepared.
    std::function<void(const MediaInput&, const media::decode::Policy&)> admit;
    // The item's modality and grid (and a video's timestamps), without its pixels.
    std::function<Item(const MediaInput&, const media::decode::Policy&)> inspect;
    // Decodes the input and writes its patch rows; claims the item before allocating its payload.
    std::function<PreparedMedia(const MediaInput&, MediaPreparation&)> prepare;
};

struct PreparedMediaSet {
    // In input order, with their patch rows assigned in that order.
    std::vector<Item> items;
    // One per item.
    std::vector<std::shared_ptr<const Payload>> payloads;
    MediaStats stats;
};

// Refuses more inputs than merged tokens in the prompt's ceiling (an item takes at least one) and
// encoded bytes above limits.decode.max_bytes. Called before the prompt is rendered.
void check_media_inputs(std::span<const MediaInput> inputs, const MediaLimits& limits);

// The items of `inputs` with their grids but no patches, after the family's admission and both
// budgets, input by input; for counting a prompt's tokens.
[[nodiscard]] std::vector<Item> inspect_media(std::span<const MediaInput> inputs,
                                              const MediaGeometry& geometry,
                                              const MediaLimits& limits, const MediaFamily& family,
                                              MediaPreprocessCache& cache,
                                              const PreparationControl& control);

// Prepares the items of `inputs` through `cache`: one request permit, the family's admission of
// every input, then each input keyed by the SHA-256 of its bytes (a cache hit, a wait on the same
// item in flight, or the family's `prepare` on the cache's workers), the items' patch rows in
// input order and both budgets. Releases the inputs' bytes; the first failure stops the remaining
// items and is rethrown after every started one has finished.
[[nodiscard]] PreparedMediaSet prepare_media(std::span<const MediaInput> inputs,
                                             const MediaGeometry& geometry,
                                             const MediaLimits& limits, const MediaFamily& family,
                                             MediaPreprocessCache& cache,
                                             const PreparationControl& control);

// The media parts of a prompt's messages, in message and part order, after check_media_inputs
// against `limits` (null without Vision: every media part is refused). `model` names the model in
// the refusal of a part outside `roles`, which holds the user role; an error of the limits is
// reported with throw_request_error.
[[nodiscard]] std::vector<MediaInput> message_media(std::vector<ChatMessage>& messages,
                                                    std::span<const ChatRole> roles,
                                                    std::string_view model,
                                                    const MediaLimits* limits);

// `ids` with the i-th `placeholder` replaced by the merged tokens of items[i] (its grid over
// `geometry`), all `placeholder` too, between the tokens `open` and `close` when given; sets the
// items' token spans. The chat template renders one placeholder per media part, and client text
// never encodes to it.
[[nodiscard]] std::vector<TokenId> expand_images(std::span<const TokenId> ids, TokenId placeholder,
                                                 std::span<Item> items,
                                                 const MediaGeometry& geometry,
                                                 std::optional<TokenId> open  = std::nullopt,
                                                 std::optional<TokenId> close = std::nullopt);

// The media part of a prompt's preparation statistics.
[[nodiscard]] PromptPreparationStats preparation_stats(const MediaStats& media) noexcept;

// The live media bytes that the prepared patches of one prompt at `prompt_tokens` merged tokens
// take (the cache's largest request); throws std::invalid_argument, naming
// --max-prompt-vision-tokens and --media-live-mib, when they exceed `media_live_bytes`.
[[nodiscard]] std::size_t require_live_capacity(const MediaGeometry& geometry,
                                                std::uint64_t prompt_tokens,
                                                std::size_t media_live_bytes);

} // namespace ninfer::models::vision
