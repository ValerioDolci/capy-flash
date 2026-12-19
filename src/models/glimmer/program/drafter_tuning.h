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
    {2048, 14.8, 10.6},
    {16384, 15.6, 10.7},
    {65536, 18.0, 11.2},
    {262144, 31.1, 12.8},
    {524288, 48.5, 14.9},
    {1048576, 83.5, 19.1},
}};

} // namespace ninfer::models::glimmer::detail::tuning
