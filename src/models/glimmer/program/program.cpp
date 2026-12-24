#include "models/glimmer/program/program.h"

#include "models/glimmer/execution/parameters.h"
#include "models/glimmer/program/program_impl.h"
#include "models/lanes/program_impl.h"

#include <memory>
#include <utility>

namespace ninfer::models::glimmer {

detail::SequenceLayout ProgramFamily::plan_layout(const Parameters& parameters,
                                                  const Parameters* peer_parameters,
                                                  const EngineOptions& options) {
    return detail::plan_sequence_layout(parameters, peer_parameters, options);
}

std::unique_ptr<detail::ProgramImpl>
ProgramFamily::make_program(const Parameters& parameters, const Parameters* peer_parameters,
                            const lanes::PlannedSequence<Layout>& plan,
                            ExecutionContext& execution) {
    return std::make_unique<detail::ProgramImpl>(
        plan, detail::make_program_execution(parameters, peer_parameters, plan.layout, execution));
}

} // namespace ninfer::models::glimmer

template struct ninfer::models::lanes::ProgramContract<ninfer::models::glimmer::ProgramFamily>;
