#include "hyowon/time/time_stepper.hpp"

#include "hyowon/math/exact_geometric_mean.hpp"

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace hyowon {
namespace time {

namespace {

constexpr core::Real maximum_steps = 1e7;

// KDK needs two non-empty kick intervals.
core::Real geometric_half_step(core::Real begin, core::Real end) {
    const core::Real half = math::exact_geometric_mean(begin, end);
    if (!(begin < half && half < end)) {
        std::ostringstream message;
        message.imbue(std::locale::classic());
        message << std::setprecision(std::numeric_limits<core::Real>::max_digits10)
                << "No scale factor can be represented between the ends of a time step, "
                << begin << " and " << end
                << "; check the redshifts, the output epochs and time.delta_ln_a";
        throw std::underflow_error(message.str());
    }
    return half;
}

} // namespace

TimeStep::TimeStep(core::Real a_begin, core::Real a_end)
    : a_begin_(a_begin),
      a_half_(geometric_half_step(a_begin, a_end)),
      a_end_(a_end) {}

TimeStepper::TimeStepper(core::Real a_start,
                         core::Real a_final,
                         core::Real delta_ln_a,
                         std::span<const core::Real> stop_scale_factors)
    : delta_ln_a_(delta_ln_a) {
    boundaries_.push_back(a_start);
    // A step without a representable kick time is refused here, before any
    // particle moves.
    const auto append = [this](core::Real next) {
        (void)geometric_half_step(boundaries_.back(), next);
        boundaries_.push_back(next);
    };
    std::vector<core::Real> stops(stop_scale_factors.begin(), stop_scale_factors.end());
    if (stops.empty() || stops.back() != a_final) stops.push_back(a_final);
    for (const core::Real stop : stops) {
        const core::Real anchor = boundaries_.back();
        // The last step of a segment may be longer than delta_ln_a by a millionth.
        // Otherwise rounding would add a step of a few ulp, and a force
        // calculation, where delta_ln_a divides the segment.
        const core::Real count = std::ceil(
            std::log1p((stop - anchor) / anchor) / delta_ln_a - 1e-6);
        if (!(static_cast<core::Real>(boundaries_.size()) + count <= maximum_steps)) {
            throw std::length_error(
                "time.delta_ln_a is so small that the run would need more than 10^7 steps");
        }
        for (std::uint64_t k = 1; static_cast<core::Real>(k) < count; ++k) {
            append(std::fma(
                anchor, std::expm1(delta_ln_a * static_cast<core::Real>(k)), anchor));
        }
        append(stop);
    }
}

std::optional<TimeStep> TimeStepper::next_step() {
    if (current_step_idx_ == num_steps()) return std::nullopt;
    const TimeStep step(
        boundaries_[current_step_idx_],
        boundaries_[current_step_idx_ + 1]);
    ++current_step_idx_;
    return step;
}

void TimeStepper::restore_state(std::size_t step_index, core::Real scale_factor) {
    if (step_index > num_steps() || scale_factor != boundaries_[step_index]) {
        std::ostringstream message;
        message.imbue(std::locale::classic());
        message << std::setprecision(std::numeric_limits<core::Real>::max_digits10)
                << "The checkpoint after step " << step_index << " at a = " << scale_factor
                << " is not in the step table of this version; continue from an earlier "
                   "checkpoint or with the version that wrote it";
        throw std::invalid_argument(message.str());
    }
    current_step_idx_ = step_index;
}

} // namespace time
} // namespace hyowon
