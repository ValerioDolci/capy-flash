#pragma once

#include "models/frontend/chat_frontend.h"
#include "models/frontend/output_session.h"
#include "models/glimmer/vision_config.h"
#include "ninfer/types.h"

#include <string_view>

namespace ninfer::models::glimmer {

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
// Muse Glimmer input and output semantics behind the Engine's frontend contract.
using Frontend = models::ChatFrontend<PreparedPromptData, frontend::Turn, frontend::Dialect>;

// Sampling of generation_config.json (do_sample, temperature, top_p, top_k, min_p), the same for
// the thinking and non-thinking presets: Muse Glimmer always reasons. A missing value is the
// model card's: temperature 1.0, top_p 0.95, top_k 64. The top_k cap is 64.
[[nodiscard]] ModelSamplingDefaults sampling_defaults_from(std::string_view generation_config_json);

} // namespace ninfer::models::glimmer

// Instantiated in frontend.cpp.
extern template class ninfer::models::ChatFrontend<ninfer::models::glimmer::PreparedPromptData,
                                                   ninfer::models::glimmer::frontend::Turn,
                                                   ninfer::models::glimmer::frontend::Dialect>;
