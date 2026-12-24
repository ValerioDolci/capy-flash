#pragma once

#include "models/frontend/chat_prompt.h"
#include "models/glimmer/frontend/frontend.h"
#include "models/glimmer/frontend/prompt_layout.h"

#include <string>
#include <vector>

namespace ninfer::models::glimmer {

struct PreparedPromptData : models::ChatPromptData {
    // Reusable-prefix frontiers of a chat prompt (empty layout for token prompts).
    frontend::PromptLayout layout;
    // Names of the request's tools: an emitted call name that only decorates one of them
    // ("get_weather.get_weather") is mapped back to it.
    std::vector<std::string> tool_names;
};

using PreparedPromptAccess = models::ChatPromptAccess<PreparedPromptData>;

} // namespace ninfer::models::glimmer
