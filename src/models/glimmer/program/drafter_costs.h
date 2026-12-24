#pragma once

// The cost of each kind of decode step of --spec auto as the engine measures it while it runs: a
// round of the DFlash2 drafter and a fed ordinary step, by context. The shape over the context
// comes from the table (tuning::kCosts); one scale per kind and table knot follows the measured
// times (set by the execution's startup timing, then an exponential mean of measured / table,
// kept at the knot nearest in log context), and a knot not measured yet takes the scale of the
// nearest measured knot of its kind (of the other kind, while its own has none). Faster kernels
// for one kind of step, or another board, show up from the startup and within tens of steps.
// Host only; the times are the Program's per-row wall times, which end after the execution's own
// synchronization.

#include "models/glimmer/program/drafter_tuning.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace ninfer::models::glimmer::detail {

enum class StepKind : std::uint8_t { Round, Ordinary };

class StepCosts {
public:
    // The weight of one measurement at its knot; measurements further than kClamp times the
    // current estimate count as kClamp times it.
    static constexpr double kKnotWeight = 0.05;
    static constexpr double kClamp      = 3.0;

    // Milliseconds of a step of `kind` at context `position`.
    [[nodiscard]] double ms(StepKind kind, std::uint32_t position) const noexcept;
    // Milliseconds that one more verified draft adds to a round of one row at context `position`:
    // the table's, at the scale of the rounds.
    [[nodiscard]] double column_ms(std::uint32_t position) const noexcept;
    // A step of `kind` at `position` took `ms`.
    void observe(StepKind kind, std::uint32_t position, double ms) noexcept;
    // Before any measurement (the execution's startup timing): `kind` costs `ms` at `position`.
    void calibrate(StepKind kind, std::uint32_t position, double ms) noexcept;

private:
    static constexpr std::size_t kKnots = tuning::kCosts.size();
    static constexpr std::size_t kKinds = 2;

    [[nodiscard]] static double table(StepKind kind, std::uint32_t position) noexcept;
    [[nodiscard]] double knot_scale(std::size_t kind, std::size_t knot) const noexcept;
    [[nodiscard]] double scale(StepKind kind, std::uint32_t position) const noexcept;

    std::array<std::array<double, kKnots>, kKinds> knot_{};
    std::array<std::array<bool, kKnots>, kKinds> seen_{};
};

} // namespace ninfer::models::glimmer::detail
