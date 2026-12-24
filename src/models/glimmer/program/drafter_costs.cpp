#include "models/glimmer/program/drafter_costs.h"

#include <algorithm>
#include <cmath>

namespace ninfer::models::glimmer::detail {
namespace {

[[nodiscard]] double value(const tuning::CostKnot& knot, StepKind kind) noexcept {
    return kind == StepKind::Round ? knot.round : knot.step;
}

// The segment of the table around `position`: its first knot (the last segment beyond the table).
[[nodiscard]] std::size_t segment(std::uint32_t position) noexcept {
    std::size_t i = 0;
    while (i + 2 < tuning::kCosts.size() && position >= tuning::kCosts[i + 1].context) { ++i; }
    return i;
}

// Where `position` lies in segment i: 0 at its first knot, 1 at its second (clamped below the
// table, extrapolated beyond it).
[[nodiscard]] double fraction(std::size_t i, std::uint32_t position) noexcept {
    const double a = tuning::kCosts[i].context, b = tuning::kCosts[i + 1].context;
    return std::max(0.0, (double(position) - a) / (b - a));
}

[[nodiscard]] double log_distance(std::size_t knot, double position) noexcept {
    return std::abs(std::log(double(tuning::kCosts[knot].context)) -
                    std::log(std::max(position, 1.0)));
}

[[nodiscard]] std::size_t nearest(std::uint32_t position) noexcept {
    std::size_t best = 0;
    for (std::size_t i = 1; i < tuning::kCosts.size(); ++i) {
        if (log_distance(i, position) < log_distance(best, position)) { best = i; }
    }
    return best;
}

} // namespace

double StepCosts::table(StepKind kind, std::uint32_t position) noexcept {
    const std::size_t i = segment(position);
    const double t      = fraction(i, position);
    const double a = value(tuning::kCosts[i], kind), b = value(tuning::kCosts[i + 1], kind);
    return a + (b - a) * t;
}

double StepCosts::knot_scale(std::size_t kind, std::size_t knot) const noexcept {
    // The kind's own measured knot nearest in log context, else the other kind's, else none.
    for (const std::size_t k : {kind, kKinds - 1 - kind}) {
        std::size_t best = kKnots;
        for (std::size_t i = 0; i < kKnots; ++i) {
            if (!seen_[k][i]) { continue; }
            const double at = tuning::kCosts[knot].context;
            if (best == kKnots || log_distance(i, at) < log_distance(best, at)) { best = i; }
        }
        if (best < kKnots) { return knot_[k][best]; }
    }
    return 1.0;
}

double StepCosts::scale(StepKind kind, std::uint32_t position) const noexcept {
    const auto k        = static_cast<std::size_t>(kind);
    const std::size_t i = segment(position);
    const double t      = std::min(fraction(i, position), 1.0);
    return knot_scale(k, i) + (knot_scale(k, i + 1) - knot_scale(k, i)) * t;
}

double StepCosts::ms(StepKind kind, std::uint32_t position) const noexcept {
    return table(kind, position) * scale(kind, position);
}

double StepCosts::column_ms(std::uint32_t position) const noexcept {
    const std::size_t i = segment(position);
    const double a = tuning::kCosts[i].column, b = tuning::kCosts[i + 1].column;
    return (a + (b - a) * fraction(i, position)) * scale(StepKind::Round, position);
}

void StepCosts::observe(StepKind kind, std::uint32_t position, double ms) noexcept {
    if (!(ms > 0.0)) { return; }
    const auto k        = static_cast<std::size_t>(kind);
    const double now    = this->ms(kind, position);
    const double sample = std::clamp(ms, now / kClamp, now * kClamp) / table(kind, position);
    const std::size_t i = nearest(position);
    const double knot   = knot_scale(k, i);
    knot_[k][i]         = knot + kKnotWeight * (sample - knot);
    seen_[k][i]         = true;
}

void StepCosts::calibrate(StepKind kind, std::uint32_t position, double ms) noexcept {
    if (!(ms > 0.0)) { return; }
    const auto k        = static_cast<std::size_t>(kind);
    const std::size_t i = nearest(position);
    knot_[k][i]         = ms / table(kind, position);
    seen_[k][i]         = true;
}

} // namespace ninfer::models::glimmer::detail
