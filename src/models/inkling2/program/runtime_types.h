#pragma once
#include "models/inkling2/frontend/frontend.h"
#include "models/inkling2/program/program.h"

namespace ninfer::models::inkling2 {

// The common request controller is instantiated once for this concrete model implementation.
struct RuntimeTypes : ProgramTypes {
    using Frontend        = inkling2::Frontend;
    using PreparedPrompt  = inkling2::PreparedPrompt;
    using OutputSession   = inkling2::OutputSession;
    using PublishedOutput = inkling2::PublishedOutput;
};

} // namespace ninfer::models::inkling2
