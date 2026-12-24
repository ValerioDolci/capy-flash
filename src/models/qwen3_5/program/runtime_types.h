#pragma once
#include "models/context/runtime_types.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/program/program.h"

namespace ninfer::models::qwen3_5 {

// The common request controller is instantiated once for this concrete model implementation.
struct RuntimeTypes : context::RuntimeTypes {
    using Frontend        = qwen3_5::Frontend;
    using OutputSession   = qwen3_5::OutputSession;
    using PublishedOutput = qwen3_5::PublishedOutput;
    using SequencePlanner = qwen3_5::SequencePlanner;
    using SequencePlan    = qwen3_5::SequencePlan;
};

} // namespace ninfer::models::qwen3_5
