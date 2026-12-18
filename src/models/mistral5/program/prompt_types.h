#pragma once

// The frontend types the Program consumes (runtime_types.h, PreparedPromptData) and the one place
// the family frontend (frontend/, library ninfer_mistral5_frontend) is built for an instance.

#include "models/mistral5/frontend/frontend.h"
#include "models/mistral5/frontend/prepared_prompt.h"
#include "models/mistral5/resources.h"
#include "ninfer/types.h"

namespace ninfer::models::mistral5 {

// The family frontend over the Text component's resources (tekken, params.json) for `options`.
[[nodiscard]] Frontend make_model_frontend(const FrontendResources& resources,
                                           const EngineOptions& options);

// The chat format LoadSummary names.
[[nodiscard]] ChatFormat model_chat_format() noexcept;

} // namespace ninfer::models::mistral5
