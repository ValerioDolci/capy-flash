#pragma once
#include "models/glimmer/frontend/frontend.h"
#include "models/glimmer/program/program.h"

namespace ninfer::models::glimmer {

// The common request controller is instantiated once for this concrete model implementation.
struct RuntimeTypes : ProgramTypes {
    using Frontend        = glimmer::Frontend;
    using PreparedPrompt  = glimmer::PreparedPrompt;
    using OutputSession   = glimmer::OutputSession;
    using PublishedOutput = glimmer::PublishedOutput;
};

} // namespace ninfer::models::glimmer
