#include "models/glimmer/program/drafter_choice.h"

#include <algorithm>

namespace ninfer::models::glimmer::detail {

bool DrafterChoice::choose(std::uint32_t frontier, const StepCosts& costs) {
    const double round  = costs.ms(StepKind::Round, frontier);
    const double step   = costs.ms(StepKind::Ordinary, frontier);
    const double tokens = 1.0 + mean_;
    // A round pays, or the ordinary steps since the last round cover a probe's expected loss.
    probe_ = tokens / round < (1.0 - kMargin) / step;
    if (!probe_ || plain_ms_ * kProbeShare >= round - tokens * step) {
        plain_ms_ = 0.0;
        ++rounds_;
        return true;
    }
    plain_ms_ += step;
    ++steps_;
    return false;
}

void DrafterChoice::observe(std::uint32_t accepted) {
    if (probe_) { seen_ = std::min(seen_, kProbeRounds); }
    ++seen_;
    mean_ += std::max(kWeight, 1.0 / double(seen_)) * (double(accepted) - mean_);
}

} // namespace ninfer::models::glimmer::detail
