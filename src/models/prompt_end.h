#pragma once

// What a model says after a prompt's last token, kept on the Host beside the state at that point:
// the same prompt asked again chooses its first token from it and runs no token of the prompt, so
// its answer has the bits of the first time, however the prompt was cut into chunks.

#include "ninfer/types.h"

#include <cstdint>
#include <vector>

namespace ninfer::models {

struct PromptEnd {
    std::uint32_t frontier = 0; // the prompt's tokens; 0: nothing is kept
    TokenId argmax         = 0; // the token a greedy row without penalties takes
    std::vector<float> logits;  // of every vocabulary token, as the Host sampler reads them
};

} // namespace ninfer::models
