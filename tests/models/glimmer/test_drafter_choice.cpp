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
// 4. a calibration that makes long rounds cheap makes rounds pay there;
// 5. rows that step together: one row chooses as alone; a round pays by the sum of the rows'
// tokens,
//    each bounded by the drafts it verifies, so a row that accepts nothing still drafts beside one
//    that accepts, and rows that verify none do not; a probe waits for the row that drafted last;
//    a round of fewer drafts never lowers the mean of a row that accepted them all;
// 6. what an adaptive round weighs its drafts with: a token at the time of the lane's better step,
//    a column at the table's price times the rounds' scale; and its block: the long one while the
//    lane's last rounds accepted many drafts.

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
            StepCosts dear;
            dear.calibrate(StepKind::Round, longest, 4.5 * kCosts.back().step);
            dear.calibrate(StepKind::Ordinary, longest, kCosts.back().step);
            const double gap = probe_gap(dear, longest, choice.mean());
            require(gap > 1.0, "these costs make long rounds too dear");
            std::uint32_t first = 0;
            while (!choice.choose(longest, dear)) { ++first; }
            require(first >= gap && first <= gap + 1.0,
                    "such a request starts with ordinary steps and probes after " +
                        std::to_string(gap) + " of them, not " + std::to_string(first));
        }
        {
            StepCosts cheap;
            cheap.calibrate(StepKind::Round, longest, 1.5 * kCosts.back().step);
            cheap.calibrate(StepKind::Ordinary, longest, kCosts.back().step);
            DrafterChoice choice;
            require(choice.choose(longest, cheap), "cheap long rounds pay");
        }
        {
            using Row = DrafterChoice::Row;
            // One row, step by step, as a lane alone.
            for (const std::uint32_t position : {shortest, longest}) {
                DrafterChoice alone, row;
                for (std::uint32_t i = 0; i < 900; ++i) {
                    const Row rows[] = {{&row, 7}};
                    const bool round = alone.choose(position, table);
                    require(DrafterChoice::choose(rows, position, table) == round,
                            "one row chooses otherwise than a lane alone");
                    if (!round) { continue; }
                    alone.observe(i % 4 / 3);
                    row.observe(i % 4 / 3, 7);
                }
                require(alone.steps() > 0 && alone.steps() == row.steps() &&
                            alone.rounds() == row.rounds() && near(alone.mean(), row.mean()),
                        "one row counts otherwise than a lane alone");
            }
            // Two rows at 20 ms a round and 10 ms a step: a round pays from 4 tokens on.
            StepCosts pair;
            pair.calibrate(StepKind::Round, shortest, 20.0);
            pair.calibrate(StepKind::Ordinary, shortest, 10.0);
            const auto lane = [](std::uint32_t accepted) {
                DrafterChoice choice;
                for (int i = 0; i < 400; ++i) { choice.observe(accepted); }
                return choice;
            };
            DrafterChoice good = lane(5), bad = lane(0);
            const Row both[] = {{&good, 7}, {&bad, 7}};
            require(DrafterChoice::choose(both, shortest, pair), "5 + 0 drafts pay for two rows");
            const Row ends[] = {{&good, 1}, {&bad, 7}};
            require(!DrafterChoice::choose(ends, shortest, pair), "1 + 0 drafts do not");
            require(good.steps() == 1 && bad.steps() == 1 && good.rounds() == 1 &&
                        bad.rounds() == 1,
                    "every row counts the steps of all");
            // The probe: both lanes' ordinary steps cover it, from the one that drafted last on.
            DrafterChoice first = lane(0), second = lane(0);
            const Row waiting[] = {{&first, 7}};
            for (int i = 0; i < 50; ++i) { (void)DrafterChoice::choose(waiting, shortest, pair); }
            const Row probed[]  = {{&first, 7}, {&second, 7}};
            std::uint32_t steps = 0;
            while (!DrafterChoice::choose(probed, shortest, pair)) { ++steps; }
            // 20 ms for the two tokens that two rows take 10 ms for: 10 ms at 1 % of the steps.
            require(steps >= 99 && steps <= 101,
                    "a probe of two rows after " + std::to_string(steps) + " steps");
            const double before = good.mean();
            good.observe(3, 3);
            require(near(good.mean(), before), "three drafts of three lower a mean of 5");
            good.observe(2, 3);
            require(good.mean() < before, "two drafts of three do not lower it");
        }
        {
            StepCosts costs;
            require(near(costs.column_ms(shortest), kCosts.front().column) &&
                        near(costs.column_ms(longest), kCosts.back().column),
                    "an unmeasured column costs the table's");
            costs.calibrate(StepKind::Round, shortest, 2.0 * kCosts.front().round);
            costs.calibrate(StepKind::Ordinary, shortest, kCosts.front().step);
            require(near(costs.column_ms(shortest), 2.0 * kCosts.front().column),
                    "a column does not follow the scale of the rounds");
            DrafterChoice good, bad;
            for (int i = 0; i < 400; ++i) {
                good.observe(7);
                bad.observe(0);
            }
            require(near(good.price(shortest, costs).token_ms,
                         costs.ms(StepKind::Round, shortest) / (1.0 + good.mean())) &&
                        near(bad.price(shortest, costs).token_ms,
                             costs.ms(StepKind::Ordinary, shortest)) &&
                        near(good.price(shortest, costs).column_ms, costs.column_ms(shortest)) &&
                        near(good.price(shortest, costs).accepted, good.mean()),
                    "a round's drafts are not weighed at the time of the lane's better step");
        }
        {
            DrafterChoice lane;
            require(lane.deep(), "a request starts with the long block");
            for (int i = 0; i < 3; ++i) { lane.observe(1); }
            require(!lane.deep(), "a few poor rounds take the short block");
            for (int i = 0; i < 4; ++i) { lane.observe(7); }
            require(lane.deep(), "a few good rounds take the long block again");
            const DrafterChoice before = lane;
            lane.observe(2, 2);
            require(lane.deep() == before.deep(), "all of a short extent does not end the block");
        }
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("OK glimmer drafter choice\n");
    return 0;
}
