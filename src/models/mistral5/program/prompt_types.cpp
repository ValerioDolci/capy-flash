#include "models/mistral5/program/prompt_types.h"

namespace ninfer::models::mistral5 {

Frontend make_model_frontend(const FrontendResources& resources, const EngineOptions& options) {
    // The Program splits every prefill at the prompt's rewrite frontiers.
    return make_frontend(resources, {.max_context                         = options.max_context,
                                     .prefill_splits_at_rewrite_frontiers = true});
}

ChatFormat model_chat_format() noexcept { return ChatFormat::Mistral5; }

} // namespace ninfer::models::mistral5
