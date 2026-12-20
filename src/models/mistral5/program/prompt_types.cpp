#include "models/mistral5/program/prompt_types.h"

#include "models/mistral5/vision_config.h"

namespace ninfer::models::mistral5 {

Frontend make_model_frontend(const FrontendResources& resources, const EngineOptions& options) {
    // The Program splits every prefill at the prompt's rewrite frontiers.
    return make_frontend(
        resources,
        {.max_context                         = options.max_context,
         .prefill_splits_at_rewrite_frontiers = true,
         .vision_enabled                      = options.enable_vision,
         .media_cache_bytes                   = options.media_cache_bytes,
         .media_live_bytes                    = options.media_live_bytes,
         .media_preprocess_threads            = options.media_preprocess_threads,
         .max_item_vision_tokens   = options.max_vision_tokens.value_or(kDefaultMaxVisionTokens),
         .max_prompt_vision_tokens =
             options.max_prompt_vision_tokens.value_or(kDefaultMaxPromptVisionTokens)});
}

ChatFormat model_chat_format() noexcept { return ChatFormat::Mistral5; }

} // namespace ninfer::models::mistral5
