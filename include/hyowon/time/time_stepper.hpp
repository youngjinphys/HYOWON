#pragma once

#include "hyowon/core/types.hpp"

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace hyowon {
namespace time {

class TimeStep final {
public:
    // Endpoints must be finite, positive and increasing; a_half is their
    // geometric mean.
    TimeStep(core::Real a_begin, core::Real a_end);

    core::Real a_begin() const noexcept { return a_begin_; }
    core::Real a_half() const noexcept { return a_half_; }
    core::Real a_end() const noexcept { return a_end_; }

private:
    core::Real a_begin_;
    core::Real a_half_;
    core::Real a_end_;
};

class TimeStepper {
public:
    // The boundaries of all steps. Each stop and a_final are exact boundaries.
    // From a_start and from each stop the steps are delta_ln_a long in ln(a); the
    // last one before the next stop ends there. It is shorter, or longer by at
    // most a millionth of delta_ln_a.
    // The configuration has checked that 0 < a_start < a_final, delta_ln_a > 0
    // and that the stops increase strictly in (a_start, a_final]. Throws if
    // there would be more than 10^7 steps, or if a step has no representable
    // kick time.
    TimeStepper(core::Real a_start,
                core::Real a_final,
                core::Real delta_ln_a,
                std::span<const core::Real> stop_scale_factors = {});

    // The next step, or empty after the last one.
    std::optional<TimeStep> next_step();

    // Restore a step-boundary state. step_idx is the number of completed
    // forward steps and must index the precomputed boundary sequence.
    void restore_state(std::size_t step_idx, core::Real current_a);

    core::Real current_a() const { return boundaries_[current_step_idx_]; }
    core::Real delta_ln_a() const { return delta_ln_a_; }
    std::size_t current_step() const { return current_step_idx_; }
    std::size_t num_steps() const { return boundaries_.size() - 1; }

    const std::vector<core::Real>& boundaries() const { return boundaries_; }

private:
    core::Real delta_ln_a_;
    std::size_t current_step_idx_{0};
    std::vector<core::Real> boundaries_;
};

} // namespace time
} // namespace hyowon
