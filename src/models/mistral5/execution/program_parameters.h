#pragma once

// The Parameters of one rank as the Program holds them: the family's execution::Parameters with
// the Model they were made from and the rank's device ordinal.

#include "models/mistral5/execution/parameters.h"
#include "models/mistral5/model.h"

namespace ninfer::models::mistral5::execution {

struct ProgramParameters : Parameters {
    // `gdp_q8`: --m5-gdp-q8 (make_parameters); a Model's ranks are made once (ModelInstance).
    ProgramParameters(const Model& source, int rank, bool gdp_q8 = false)
        : Parameters(make_parameters(source, rank, gdp_q8)), model(source), device(rank) {}

    ProgramParameters(const ProgramParameters&)            = delete;
    ProgramParameters& operator=(const ProgramParameters&) = delete;

    const Model& model;
    const int device;
};

} // namespace ninfer::models::mistral5::execution
