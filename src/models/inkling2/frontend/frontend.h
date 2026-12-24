#pragma once

#include "models/frontend/chat_frontend.h"
#include "models/frontend/output_session.h"
#include "ninfer/types.h"

#include <cstdint>
#include <string_view>

namespace ninfer::models::inkling2 {

namespace frontend {
class Dialect;
class Turn;
} // namespace frontend

struct PreparedPromptData;

using FrontendOptions   = models::ChatFrontendOptions;
using FrontendResources = models::ChatFrontendResources;
using models::PublishedOutput;
using OutputSession  = models::OutputSession<frontend::Turn>;
using PreparedPrompt = models::ChatPrompt<PreparedPromptData>;
// Inkling 2 input and output semantics behind the Engine's frontend contract.
using Frontend = models::ChatFrontend<PreparedPromptData, frontend::Turn, frontend::Dialect>;

// The merged-token ceiling of one image without --max-vision-tokens.
inline constexpr std::uint32_t kDefaultMaxVisionTokens = 4'096;

// Sampling of generation_config.json (do_sample, temperature, top_p, top_k), the same for the
// thinking and non-thinking presets: Inkling 2 always thinks.
[[nodiscard]] ModelSamplingDefaults sampling_defaults_from(std::string_view generation_config_json);

} // namespace ninfer::models::inkling2

// Instantiated in frontend.cpp.
extern template class ninfer::models::ChatFrontend<ninfer::models::inkling2::PreparedPromptData,
                                                   ninfer::models::inkling2::frontend::Turn,
                                                   ninfer::models::inkling2::frontend::Dialect>;
