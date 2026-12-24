#pragma once
#include "models/context/runtime_types.h"
#include "models/mistral5/program/prompt_types.h"
#include "models/mistral5/program/program.h"

namespace ninfer::models::mistral5 {

// The common request controller is instantiated once for this concrete model implementation.
struct RuntimeTypes : context::RuntimeTypes {
    using Frontend        = mistral5::Frontend;
    using OutputSession   = mistral5::OutputSession;
    using PublishedOutput = mistral5::PublishedOutput;
    using SequencePlanner = mistral5::SequencePlanner;
    using SequencePlan    = mistral5::SequencePlan;
};

} // namespace ninfer::models::mistral5
