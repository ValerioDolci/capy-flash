#pragma once

#include "models/frontend/chat_prompt.h"
#include "models/inkling2/frontend/frontend.h"
#include "models/inkling2/frontend/prompt_layout.h"

namespace ninfer::models::inkling2 {

struct PreparedPromptData : models::ChatPromptData {
    // Reusable-prefix frontiers of a chat prompt (empty layout for token prompts).
    frontend::PromptLayout layout;
};

using PreparedPromptAccess = models::ChatPromptAccess<PreparedPromptData>;

} // namespace ninfer::models::inkling2
