#include "models/frontend/chat_frontend.h"

#include <fstream>
#include <iterator>
#include <stdexcept>

namespace ninfer::models {

ChatFrontendOptions chat_frontend_options(const EngineOptions& options) {
    return {.chat_template_path       = options.chat_template_path,
            .max_context              = options.max_context,
            .vision_enabled           = options.enable_vision,
            .media_cache_bytes        = options.media_cache_bytes,
            .media_live_bytes         = options.media_live_bytes,
            .media_preprocess_threads = options.media_preprocess_threads,
            .max_item_vision_tokens   = options.max_vision_tokens,
            .max_prompt_vision_tokens =
                options.max_prompt_vision_tokens.value_or(kDefaultMaxPromptVisionTokens),
            .constraint_limits = options.constraint_limits};
}

ChatTemplateSource chat_template_source(const ChatFrontendResources& resources,
                                        const ChatFrontendOptions& options) {
    if (options.chat_template_path.empty()) {
        return {.text = std::string(resources.chat_template_jinja), .name = "chat_template.jinja"};
    }
    std::ifstream stream(options.chat_template_path, std::ios::binary);
    if (!stream) {
        throw std::invalid_argument("cannot read chat template " +
                                    options.chat_template_path.string());
    }
    return {.text = {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()},
            .name = options.chat_template_path.string()};
}

} // namespace ninfer::models
