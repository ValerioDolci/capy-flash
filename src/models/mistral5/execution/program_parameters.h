#pragma once

// The Parameters of one rank as the Program holds them: the family's execution::Parameters with
// the Model they were made from and the rank's device ordinal.

#include "models/mistral5/execution/parameters.h"
#include "models/mistral5/model.h"

namespace ninfer::models::mistral5::execution {

struct ProgramParameters : Parameters {
    ProgramParameters(const Model& source, int rank)
        : Parameters(make_parameters(source, rank)), model(source), device(rank) {}

    ProgramParameters(const ProgramParameters&)            = delete;
    ProgramParameters& operator=(const ProgramParameters&) = delete;

    const Model& model;
    const int device;
};

} // namespace ninfer::models::mistral5::execution
