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

// Milliseconds of a round (K = 7) and of a fed ordinary step at a context: the shape between the
// knots; the startup timing and the measured steps scale it.
struct CostKnot {
    std::uint32_t context;
    double round;
    double step;
};

inline constexpr std::array<CostKnot, 6> kCosts{{
    {2048, 15.9, 10.5},
    {16384, 16.3, 10.6},
    {65536, 17.0, 11.0},
    {262144, 19.8, 12.6},
    {524288, 23.5, 14.7},
    {1048576, 30.9, 19.0},
}};

} // namespace ninfer::models::glimmer::detail::tuning
