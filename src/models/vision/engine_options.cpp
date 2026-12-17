#include "models/vision/engine_options.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::models::vision {

void validate_engine_options(const EngineOptions& options,
                             std::uint32_t default_max_vision_tokens) {
    if (options.enable_vision && options.media_live_bytes == 0) {
        throw std::invalid_argument(
            "Engine media_live_bytes must be nonzero when Vision is enabled");
    }
    if ((options.vision_device || options.max_vision_tokens || options.max_prompt_vision_tokens) &&
        !options.enable_vision) {
        throw std::invalid_argument(
            "Engine vision_device, max_vision_tokens and max_prompt_vision_tokens require Vision");
    }
    if (options.vision_device && std::find(options.devices.begin(), options.devices.end(),
                                           *options.vision_device) == options.devices.end()) {
        throw std::invalid_argument("Engine vision_device must be one of devices");
    }
    if (options.max_vision_tokens && (*options.max_vision_tokens < kMinimumMaxVisionTokens ||
                                      *options.max_vision_tokens > kMaximumMaxVisionTokens)) {
        throw std::invalid_argument("Engine max_vision_tokens must be in [" +
                                    std::to_string(kMinimumMaxVisionTokens) + "," +
                                    std::to_string(kMaximumMaxVisionTokens) + "]");
    }
    const std::uint32_t item_tokens = options.max_vision_tokens.value_or(default_max_vision_tokens);
    if (options.max_prompt_vision_tokens && *options.max_prompt_vision_tokens < item_tokens) {
        throw std::invalid_argument("Engine max_prompt_vision_tokens must be at least the " +
                                    std::to_string(item_tokens) +
                                    " tokens of one item (max_vision_tokens)");
    }
    if (options.media_preprocess_threads > 64) {
        throw std::invalid_argument("Engine media_preprocess_threads must be in [0,64]");
    }
}

} // namespace ninfer::models::vision
