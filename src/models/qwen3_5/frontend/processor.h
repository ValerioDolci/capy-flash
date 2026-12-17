#pragma once

#include "models/qwen3_5/frontend/chat_template.h"
#include "models/qwen3_5/frontend/tokenizer.h"

#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/vision/media_cache.h"
#include "models/vision/media_preparation.h"
#include "models/vision/prompt_media.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::qwen3_5::frontend {

// The patch geometry of the Qwen processor in the common media preparation: 2x2 patches of
// kPreparedVisionPatchFeatures values per merged token.
inline constexpr vision::MediaGeometry kMediaGeometry{
    .merge          = 2,
    .patch_features = kPreparedVisionPatchFeatures,
};

struct ProcessorOptions {
    std::uint64_t image_min_pixels = 32ULL * 32ULL;
    std::uint64_t image_max_pixels = 1024ULL * 1024ULL;
    std::uint64_t video_min_pixels = 128ULL * 32ULL * 32ULL;
    std::uint64_t video_max_pixels = 4ULL * 1024ULL * 1024ULL;
    // Encoded bytes are aggregate per prompt. Decode limits are per item; the fixed worker pool
    // bounds concurrently decoded media.
    std::size_t max_encoded_media_bytes    = kMaximumPromptMediaBytes;
    std::uint64_t max_decoded_pixels       = 64ULL * 1024ULL * 1024ULL;
    std::uint64_t max_decoded_video_pixels = 128ULL * 1024ULL * 1024ULL;
    int max_video_source_frames            = 100'000;
    double max_video_duration_seconds      = 600.0;
    // Merged-token ceiling of all media of one prompt.
    std::uint64_t max_vision_tokens = kDefaultMaxPromptVisionTokens;
    // Merged-token ceiling of one item; the Vision encode workspace is planned for it.
    std::uint64_t max_item_vision_tokens = kMaximumVisionItemTokens;
    double video_fps                     = 2.0;
    int video_min_frames                 = 4;
    int video_max_frames                 = 768;
};

// Bounds one image or video item to `tokens` merged Vision tokens: the image and video pixel
// ceilings become the pixels those tokens cover, so larger media are resized, and an item that
// still exceeds them is rejected. Throws std::invalid_argument when `tokens` exceeds the per-item
// execution ceiling or covers fewer pixels than the registered image or video minimum.
void limit_item_vision_tokens(ProcessorOptions& options, std::uint64_t tokens);

struct ProcessedInput {
    bool starts_in_reasoning = false;
    std::vector<int> input_ids;
    std::vector<std::uint8_t> token_types;
    // Axis-major [3, input_ids.size()] in temporal, height, width order.
    std::vector<std::int32_t> positions;
    std::int32_t rope_delta = 0;
    std::vector<vision::Item> vision_items;
    // One immutable row-major [raw_patches, 1536] payload per Vision item.
    std::vector<std::shared_ptr<const vision::Payload>> media_payloads;
    std::optional<RewriteCheckpointSpec> rewrite_checkpoint;
    std::vector<std::uint32_t> rewrite_execution_frontiers;
    std::vector<std::optional<std::uint32_t>> message_boundaries;
    std::vector<std::optional<std::uint32_t>> cache_boundaries;
    vision::MediaStats stats;
    double tokenize_seconds = 0.0;

    [[nodiscard]] std::span<const std::int32_t> position_axis(int axis) const;
};

struct EncodedChat {
    std::vector<int> input_ids;

    struct MediaTokenRun {
        vision::TokenSpan tokens;
        vision::Modality modality = vision::Modality::Image;
        std::size_t item_index    = 0;
        std::size_t frame_index   = 0;
    };

    std::vector<MediaTokenRun> media_token_runs;
    std::optional<RewriteCheckpointSpec> rewrite_checkpoint;
    std::vector<std::uint32_t> rewrite_execution_frontiers;
    std::vector<std::optional<std::uint32_t>> message_boundaries;
    std::vector<std::optional<std::uint32_t>> cache_boundaries;
};

EncodedChat
encode_rendered_chat(const Tokenizer& tokenizer, const RenderedChat& rendered,
                     std::size_t maximum_tokens = std::numeric_limits<std::size_t>::max());

class Processor {
public:
    Processor(const Tokenizer& tokenizer, const CompiledChatTemplate& chat_template,
              ProcessorOptions options, std::shared_ptr<vision::MediaPreprocessCache> media_cache);

    [[nodiscard]] std::size_t count_tokens(std::vector<ChatMessage> messages,
                                           ChatRenderOptions render_options  = {},
                                           const PreparationControl& control = {}) const;

    ProcessedInput
    process(std::vector<ChatMessage> messages, ChatRenderOptions render_options = {},
            const PreparationControl& control = {},
            std::size_t maximum_prompt_tokens = std::numeric_limits<std::size_t>::max()) const;

private:
    const Tokenizer& tokenizer_;
    const CompiledChatTemplate& chat_template_;
    ProcessorOptions options_;
    std::shared_ptr<vision::MediaPreprocessCache> media_cache_;
};

} // namespace ninfer::models::qwen3_5::frontend
