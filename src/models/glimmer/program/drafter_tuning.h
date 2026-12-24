// The constants of --spec auto's choice (drafter_choice.h) and the initial step costs
// (drafter_costs.h) of Muse Glimmer 1.5. What they were measured on, and how, is in
// drafter_tuning.json beside this file (docs/maintainer/glimmer-model.md, "Choosing the step:
// --spec auto").
#pragma once

#include <array>
#include <cstdint>

namespace ninfer::models::glimmer::detail::tuning {

// The acceptance: a request starts from kPriorMean accepted drafts per round, worth kPriorRounds
// rounds; then each round moves the mean by the running mean's weight until it falls to kWeight,
// and a round between ordinary steps (a probe) restarts the running mean from the mean held as
// kProbeRounds rounds.
inline constexpr double kPriorMean          = 2.5;
inline constexpr std::uint32_t kPriorRounds = 1;
inline constexpr double kWeight             = 0.05;
inline constexpr std::uint32_t kProbeRounds = 3;

// Ordinary steps while a round's expected tokens per millisecond are below (1 - kMargin) times
// an ordinary step's; then a probe round once its expected loss against the ordinary steps is at
// most kProbeShare of their time since the last round.
inline constexpr double kMargin     = 0.0;
inline constexpr double kProbeShare = 0.01;

// Milliseconds of a round that verifies kCostDrafts drafts, of a fed ordinary step and of one more
// verified draft of a round at a context: the shape between the knots; the startup timing and the
// measured steps scale it.
struct CostKnot {
    std::uint32_t context;
    double round;
    double step;
    double column;
};

inline constexpr std::uint32_t kCostDrafts = 7;

inline constexpr std::array<CostKnot, 6> kCosts{{
    {2048, 15.9, 10.5, 0.23},
    {16384, 16.3, 10.6, 0.25},
    {65536, 17.0, 11.0, 0.34},
    {262144, 19.8, 12.6, 0.69},
    {524288, 23.5, 14.7, 1.16},
    {1048576, 30.9, 19.0, 2.1},
}};

// The chance that a draft is kept when the ones before it are (speculative/width.h), logistic in
//   bias + lead min(lead, kLeadCap) + log_least log(least lead so far)
//        + first (the block's first draft) + place / (its place, from 1)
// with leads below kLeadFloor taken as that.
struct KeepChance {
    double bias;
    double lead;
    double log_least;
    double first;
    double place;
};

inline constexpr double kLeadFloor = 1e-3;
inline constexpr double kLeadCap   = 12.0;
// Leads of draws with the text's noise (at the request's temperature), and of greedy choices.
inline constexpr KeepChance kSampledKeep{-0.372, 0.571, 0.151, 0.775, -0.983};
inline constexpr KeepChance kGreedyKeep{-0.047, 0.559, 0.121, 0.748, -1.237};

// With --adaptive-draft: the block of N drafts instead of K while the lane's fast mean of accepted
// drafts per round (from kFastPrior, each round weighing kFastWeight) is at least kDeepMean.
inline constexpr double kFastPrior  = 3.0;
inline constexpr double kFastWeight = 0.3;
inline constexpr double kDeepMean   = 3.0;

} // namespace ninfer::models::glimmer::detail::tuning
