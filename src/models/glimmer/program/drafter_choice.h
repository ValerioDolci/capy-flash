#pragma once

// What a lane's next decode step is under --spec auto: a round of the artifact's DFlash2 drafter
// (K drafts verified in one forward of K + 1 columns) or an ordinary step. A round's cost grows
// with the context much faster than a step's (every round verifies K + 1 columns over the whole
// K/V of the global layers), so drafting pays at short contexts and stops paying at long ones,
// sooner the fewer drafts the text gets accepted. The constants are in drafter_tuning.h.
//
// The measure: the lane keeps a mean of the drafts its rounds accepted, starting from kPriorMean
// worth kPriorRounds rounds; each round moves it by the running mean's weight until that falls to
// kWeight. A round between ordinary steps (a probe) restarts the running mean from the mean held
// as kProbeRounds rounds: a lucky probe turns the lane back to rounds for a few of them only, a
// real change of the text keeps it there. At the anchor's position, a round
// yields (1 + mean) tokens in StepCosts' round time and an ordinary step one token in its step
// time (both measured while the engine runs, as a function of the context).
//
// The choice: a round while its tokens per millisecond are at least (1 - kMargin) times an
// ordinary step's; otherwise ordinary steps (which feed the drafter's context), and a probe round
// once the ordinary steps since the last round have taken enough time that the probe's expected
// loss against them, round - (1 + mean) step, is at most kProbeShare of it. A request whose context
// makes rounds too dear for its expected acceptance starts with ordinary steps.
//
// Rows that step together take one choice: a round yields the sum over the rows of
// 1 + min(mean, extent) tokens, extent the drafts the round verifies of the row, against one token
// per row of an ordinary step, at the costs of that many rows; a probe waits until every row's
// ordinary steps cover its expected loss.
//
// With --adaptive-draft N the lane also chooses the drafter's block of its rounds alone, K drafts
// or N: N while a second mean of the accepted drafts, which follows the text faster, is high.

#include "models/glimmer/program/drafter_costs.h"
#include "models/glimmer/program/drafter_tuning.h"
#include "models/glimmer/program/speculative/width.h"

#include <cstdint>
#include <span>

namespace ninfer::models::glimmer::detail {

class DrafterChoice {
public:
    static constexpr double kPriorMean          = tuning::kPriorMean;
    static constexpr std::uint32_t kPriorRounds = tuning::kPriorRounds;
    static constexpr double kWeight             = tuning::kWeight;
    static constexpr std::uint32_t kProbeRounds = tuning::kProbeRounds;
    static constexpr double kMargin             = tuning::kMargin;
    static constexpr double kProbeShare         = tuning::kProbeShare;

    // Whether the next step of a lane whose anchor is at position `frontier` is a round (true) or
    // an ordinary step (false).
    [[nodiscard]] bool choose(std::uint32_t frontier, const StepCosts& costs);

    // One row of a step of several: its lane's choice and the drafts a round would verify of it.
    struct Row {
        DrafterChoice* choice = nullptr;
        std::uint32_t extent  = 0;
    };

    // Whether the next step of `rows` together, at mean position `frontier`, is a round; `costs`
    // are those of that many rows.
    [[nodiscard]] static bool choose(std::span<const Row> rows, std::uint32_t frontier,
                                     const StepCosts& costs);

    // What a token and one more verified draft are worth to the lane at `frontier`: the time per
    // token of the better of a round and an ordinary step, the draft's column, and the mean.
    [[nodiscard]] speculative::WidthPrice price(std::uint32_t frontier,
                                                const StepCosts& costs) const noexcept;

    // Whether a round of this lane alone drafts the N tokens of --adaptive-draft, not K.
    [[nodiscard]] bool deep() const noexcept { return fast_ >= tuning::kDeepMean; }

    // After a round that accepted `accepted` drafts.
    void observe(std::uint32_t accepted);
    // After a round that may have verified fewer drafts than a round of this lane alone, `extent`:
    // when it accepted them all, more would have been accepted or none, so the mean never falls.
    void observe(std::uint32_t accepted, std::uint32_t extent);

    // The mean of accepted drafts per round, and the rounds and ordinary steps chosen so far.
    [[nodiscard]] double mean() const noexcept { return mean_; }

    [[nodiscard]] std::uint32_t rounds() const noexcept { return rounds_; }

    [[nodiscard]] std::uint32_t steps() const noexcept { return steps_; }

private:
    void take(bool round, double step_ms);
    void average(double accepted);

    double mean_          = kPriorMean;
    double fast_          = tuning::kFastPrior; // the block's mean
    std::uint32_t seen_   = kPriorRounds;       // rounds the mean holds, the prior's included
    std::uint32_t rounds_ = 0;
    std::uint32_t steps_  = 0;
    double plain_ms_      = 0.0;   // milliseconds of ordinary steps since the last round
    bool probe_           = false; // rounds do not pay: the last round was a probe
};

} // namespace ninfer::models::glimmer::detail
