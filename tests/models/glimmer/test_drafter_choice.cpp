// --spec auto's choice of Glimmer between a DFlash2 round and an ordinary step
// (models/glimmer/program/drafter_choice.h) and its step costs (drafter_costs.h), host only:
//
// 1. the step costs: the table at first; a startup calibration scales its knot, and the knots not
//    timed take the nearest timed knot's scale; measurements move the knot they fall at, outliers
//    count as kClamp times the estimate;
// 2. at the shortest context a request starts with rounds; rounds that accept nothing turn it to
//    ordinary steps, with a probe round once the steps since the last round cover kProbeShare of
//    its expected loss; probes that accept every draft bring the rounds back, and a probe's lucky
//    acceptance alone gives only a few rounds;
// 3. at the longest context, where a round costs more than its expected tokens, a request starts
//    with ordinary steps, and its first probe waits for the same share;
// 4. a calibration that makes long rounds cheap makes rounds pay there.

#include "models/glimmer/program/drafter_choice.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace {

namespace gl = ninfer::models::glimmer::detail;
using gl::DrafterChoice;
using gl::StepCosts;
using gl::StepKind;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

bool near(double a, double b) { return std::abs(a - b) <= 1e-9 * std::max(1.0, std::abs(b)); }

constexpr auto& kCosts = gl::tuning::kCosts;

// Steps of a lane at `position` whose rounds accept `accepted` drafts; returns the rounds.
std::uint32_t run(DrafterChoice& choice, const StepCosts& costs, std::uint32_t position,
                  std::uint32_t steps, std::uint32_t accepted) {
    std::uint32_t rounds = 0;
    for (std::uint32_t i = 0; i < steps; ++i) {
        if (choice.choose(position, costs)) {
            choice.observe(accepted);
            ++rounds;
        }
    }
    return rounds;
}

// Ordinary steps between two probes at `position` for a lane whose mean is `mean`.
double probe_gap(const StepCosts& costs, std::uint32_t position, double mean) {
    const double round = costs.ms(StepKind::Round, position);
    const double step  = costs.ms(StepKind::Ordinary, position);
    return std::ceil((round - (1.0 + mean) * step) / (DrafterChoice::kProbeShare * step));
}

} // namespace

int main() {
    try {
        const std::uint32_t shortest = kCosts.front().context, longest = kCosts.back().context;
        {
            StepCosts costs;
            require(near(costs.ms(StepKind::Round, shortest), kCosts.front().round) &&
                        near(costs.ms(StepKind::Ordinary, longest), kCosts.back().step),
                    "unmeasured costs are the table's");
            costs.calibrate(StepKind::Round, shortest, 2.0 * kCosts.front().round);
            require(near(costs.ms(StepKind::Round, shortest), 2.0 * kCosts.front().round) &&
                        near(costs.ms(StepKind::Round, longest), 2.0 * kCosts.back().round),
                    "a calibrated knot scales the knots not timed");
            require(near(costs.ms(StepKind::Ordinary, longest), 2.0 * kCosts.back().step),
                    "a kind not timed takes the other kind's scale");
            costs.calibrate(StepKind::Round, longest, kCosts.back().round);
            require(near(costs.ms(StepKind::Round, longest), kCosts.back().round) &&
                        near(costs.ms(StepKind::Round, shortest), 2.0 * kCosts.front().round),
                    "each calibrated knot keeps its own scale");
            const double before = costs.ms(StepKind::Round, longest);
            costs.observe(StepKind::Round, longest, 100.0 * before);
            require(near(costs.ms(StepKind::Round, longest),
                         before * (1.0 + StepCosts::kKnotWeight * (StepCosts::kClamp - 1.0))),
                    "an outlier counts as kClamp times the estimate");
            costs.observe(StepKind::Ordinary, kCosts[1].context, 0.5 * kCosts[1].step);
            require(costs.ms(StepKind::Ordinary, kCosts[1].context) < 2.0 * kCosts[1].step,
                    "a measurement moves its knot");
        }
        const StepCosts table;
        {
            DrafterChoice choice;
            require(choice.choose(shortest, table), "a short request starts with rounds");
            choice.observe(0);
            (void)run(choice, table, shortest, 400, 0);
            require(choice.steps() > 0, "rounds that accept nothing turn to ordinary steps");
            // From one probe to the next: the gap at the lane's mean after the first.
            while (!choice.choose(shortest, table)) {}
            choice.observe(0);
            const double gap  = probe_gap(table, shortest, choice.mean());
            std::uint32_t got = 0;
            while (!choice.choose(shortest, table)) { ++got; }
            choice.observe(0);
            require(std::abs(double(got) - gap) <= 1.0, "a probe every " + std::to_string(gap) +
                                                            " ordinary steps, not every " +
                                                            std::to_string(got));
            const std::uint32_t back = run(choice, table, shortest, 400, 15);
            require(back > 300, "probes that accept every draft bring the rounds back");
            // Back to rounds that accept nothing: ordinary steps again. A probe that accepts all
            // 7 drafts turns the lane back to rounds until the restarted running mean falls to
            // the threshold, fewer than an exponential mean of weight kWeight would take.
            (void)run(choice, table, shortest, 400, 0);
            while (!choice.choose(shortest, table)) {}
            choice.observe(7);
            const double threshold =
                table.ms(StepKind::Round, shortest) / table.ms(StepKind::Ordinary, shortest) - 1.0;
            const double slow =
                std::log(choice.mean() / threshold) / -std::log(1.0 - DrafterChoice::kWeight);
            std::uint32_t lucky = 0;
            while (choice.choose(shortest, table)) {
                choice.observe(0);
                ++lucky;
            }
            require(lucky >= 1 && double(lucky) < 0.6 * slow,
                    "a lucky probe gave " + std::to_string(lucky) +
                        " rounds (exponential: " + std::to_string(slow) + ")");
        }
        {
            DrafterChoice choice;
            const double gap = probe_gap(table, longest, choice.mean());
            require(gap > 1.0, "the table's longest context makes rounds too dear");
            std::uint32_t first = 0;
            while (!choice.choose(longest, table)) { ++first; }
            require(first >= gap && first <= gap + 1.0,
                    "a long request starts with ordinary steps and probes after " +
                        std::to_string(gap) + " of them, not " + std::to_string(first));
        }
        {
            StepCosts cheap;
            cheap.calibrate(StepKind::Round, longest, 1.5 * kCosts.back().step);
            cheap.calibrate(StepKind::Ordinary, longest, kCosts.back().step);
            DrafterChoice choice;
            require(choice.choose(longest, cheap), "cheap long rounds pay");
        }
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("OK glimmer drafter choice\n");
    return 0;
}
