#include "models/glimmer/program/drafter_choice.h"

#include <algorithm>
#include <limits>

namespace ninfer::models::glimmer::detail {

bool DrafterChoice::choose(std::uint32_t frontier, const StepCosts& costs) {
    const double round  = costs.ms(StepKind::Round, frontier);
    const double step   = costs.ms(StepKind::Ordinary, frontier);
    const double tokens = 1.0 + mean_;
    // A round pays, or the ordinary steps since the last round cover a probe's expected loss.
    probe_            = tokens / round < (1.0 - kMargin) / step;
    const bool drafts = !probe_ || plain_ms_ * kProbeShare >= round - tokens * step;
    take(drafts, step);
    return drafts;
}

bool DrafterChoice::choose(std::span<const Row> rows, std::uint32_t frontier,
                           const StepCosts& costs) {
    const double round = costs.ms(StepKind::Round, frontier);
    const double step  = costs.ms(StepKind::Ordinary, frontier);
    const double alone = double(rows.size()); // an ordinary step's tokens
    double tokens      = 0.0;
    double plain       = std::numeric_limits<double>::infinity();
    for (const Row& row : rows) {
        tokens += 1.0 + std::min(row.choice->mean_, double(row.extent));
        plain = std::min(plain, row.choice->plain_ms_);
    }
    const bool probe  = tokens / round < (1.0 - kMargin) * alone / step;
    const bool drafts = !probe || plain * kProbeShare >= round - tokens * step / alone;
    for (const Row& row : rows) {
        row.choice->probe_ = probe;
        row.choice->take(drafts, step);
    }
    return drafts;
}

speculative::WidthPrice DrafterChoice::price(std::uint32_t frontier,
                                             const StepCosts& costs) const noexcept {
    return {.token_ms  = std::min(costs.ms(StepKind::Round, frontier) / (1.0 + mean_),
                                  costs.ms(StepKind::Ordinary, frontier)),
            .column_ms = costs.column_ms(frontier),
            .accepted  = mean_};
}

void DrafterChoice::take(bool round, double step_ms) {
    if (round) {
        plain_ms_ = 0.0;
        ++rounds_;
    } else {
        plain_ms_ += step_ms;
        ++steps_;
    }
}

void DrafterChoice::observe(std::uint32_t accepted) {
    average(double(accepted));
    fast_ += tuning::kFastWeight * (double(accepted) - fast_);
}

void DrafterChoice::observe(std::uint32_t accepted, std::uint32_t extent) {
    const double taken = double(accepted);
    average(accepted < extent ? taken : std::max(taken, mean_));
    fast_ += tuning::kFastWeight * ((accepted < extent ? taken : std::max(taken, fast_)) - fast_);
}

void DrafterChoice::average(double accepted) {
    if (probe_) { seen_ = std::min(seen_, kProbeRounds); }
    ++seen_;
    mean_ += std::max(kWeight, 1.0 / double(seen_)) * (accepted - mean_);
}

} // namespace ninfer::models::glimmer::detail
