#include "hyowon/analysis/halo_derived_properties.hpp"

#include "exact_halo_moments.hpp"
#include "hyowon/math/periodic_box.hpp"

#include <algorithm>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace hyowon::analysis {
namespace {

// Integer units avoid both cancellation in Q-2*c*S+c*c*W and rounded
// comparisons between equal minima. Common powers of two are removed before
// arithmetic, so ordinary equal-mass samples use small integers.
using CenterInteger = moment_detail::Integer;

using moment_detail::binary64_integer_low_bit;
using moment_detail::binary64_integer_units;

// The periodic mass center is the coordinate-wise intrinsic (Fréchet) mean
// on the cubic torus: it minimizes the mass-weighted sum of squared periodic
// geodesic distances. Each axis is piecewise quadratic between antipodes, so
// sorting those breakpoints gives the global minimum without an empirical
// resultant-length threshold or the chordal bias of the circular mean.
core::Real periodic_center_coordinate(
    const core::ParticleStore& particles,
    std::span<const std::size_t> members,
    std::span<const core::Real> positions,
    core::Real box_size) {
    struct Event {
        CenterInteger breakpoint;
        CenterInteger weight;
        CenterInteger initial_lift;
    };
    int weight_shift = std::numeric_limits<int>::max();
    // Doubled coordinates start in 2^-1075 physical units. Keep at least
    // one factor of two in the integer box so every antipode is integral.
    int coordinate_shift = binary64_integer_low_bit(box_size);
    for (const std::size_t index : members) {
        weight_shift = std::min(
            weight_shift, binary64_integer_low_bit(particles.mass_at(index)));
        const core::Real coordinate = positions[index];
        if (coordinate != 0.0) {
            coordinate_shift = std::min(
                coordinate_shift, binary64_integer_low_bit(coordinate) + 1);
        }
    }
    const CenterInteger box = binary64_integer_units(box_size, coordinate_shift - 1);
    const CenterInteger half_box = box >> 1;
    CenterInteger total_weight = 0;
    CenterInteger weighted_coordinate = 0;
    CenterInteger weighted_square = 0;
    std::vector<Event> events;
    events.reserve(members.size());
    for (const std::size_t index : members) {
        CenterInteger weight = binary64_integer_units(
            particles.mass_at(index), weight_shift);
        const CenterInteger coordinate = binary64_integer_units(
            positions[index], coordinate_shift - 1);
        CenterInteger lift = coordinate;
        if (coordinate > half_box) lift -= box;
        total_weight += weight;
        weighted_coordinate += weight * lift;
        weighted_square += weight * lift * lift;
        CenterInteger breakpoint = coordinate + half_box;
        if (breakpoint >= box) breakpoint -= box;
        // An antipode at zero already has the right-hand +half_box lift.
        if (breakpoint != 0) {
            events.push_back({std::move(breakpoint), std::move(weight), std::move(lift)});
        }
    }
    std::sort(events.begin(), events.end(), [](const Event& lhs, const Event& rhs) {
        return lhs.breakpoint < rhs.breakpoint;
    });

    bool have_best = false;
    bool non_unique = false;
    CenterInteger best_objective;
    CenterInteger best_numerator;
    const auto consider_interval = [&](const CenterInteger& left, const CenterInteger& right) {
        // At each antipode the derivative has a strictly negative jump;
        // such a corner cannot be a local minimum. Every global minimum
        // is therefore a stationary quadratic mean S/W in its interval.
        // Closed endpoints also include the identical zero/box candidate.
        if (weighted_coordinate < total_weight * left
            || weighted_coordinate > total_weight * right) return;
        CenterInteger objective = total_weight * weighted_square
            - weighted_coordinate * weighted_coordinate;
        CenterInteger canonical_numerator = weighted_coordinate;
        if (canonical_numerator == total_weight * box) canonical_numerator = 0;
        if (!have_best || objective < best_objective) {
            have_best = true;
            non_unique = false;
            best_objective = std::move(objective);
            best_numerator = std::move(canonical_numerator);
        } else if (objective == best_objective && canonical_numerator != best_numerator) {
            non_unique = true;
        }
    };
    CenterInteger interval_left = 0;
    std::size_t event_index = 0;
    while (event_index < events.size()) {
        const CenterInteger& breakpoint = events[event_index].breakpoint;
        consider_interval(interval_left, breakpoint);
        std::size_t next_event = event_index;
        do {
            const Event& event = events[next_event];
            weighted_coordinate += event.weight * box;
            weighted_square += event.weight * box * (2 * event.initial_lift + box);
            ++next_event;
        } while (next_event < events.size() && events[next_event].breakpoint == breakpoint);
        interval_left = breakpoint;
        event_index = next_event;
    }
    consider_interval(interval_left, box);
    if (non_unique) {
        throw std::invalid_argument(
            "The periodic mass center of a FoF group that spans the box is not unique; "
            "use a smaller --fof-linking-length-b");
    }
    // The mean lies in [0, box]; one that rounds to zero is zero.
    return math::wrap(moment_detail::round_moment(
        best_numerator, total_weight, coordinate_shift - 1075), box_size);
}

} // namespace

HaloDerivedProperties HaloDerivedPropertyAnalyzer::compute(
    const core::ParticleStore& particles,
    const halo::FoFMembership& membership,
    core::Real box_size,
    core::Real scale_factor) {
    const std::span<const std::size_t> members = membership.particle_indices;

    const std::span<const core::Real> positions[3]{
        particles.get_positions_x(),
        particles.get_positions_y(),
        particles.get_positions_z()};

    HaloDerivedProperties result;
    result.halo_id = membership.id;
    result.particle_count = members.size();
    const auto center = [&](int axis) {
        return periodic_center_coordinate(
            particles, members, positions[axis], box_size);
    };
    result.center_of_mass = {center(0), center(1), center(2)};

    const auto m = moment_detail::collect_moments<true>(
        particles, result.center_of_mass, box_size, members);
    const auto a = moment_detail::dyadic(scale_factor);
    const int p = m.momentum_exponent();
    const int r = m.position_exponent();
    const int mass = m.mass_exponent();
    const auto vector = [](const auto& component) {
        return core::Vec3{component(0), component(1), component(2)};
    };
    using moment_detail::round_moment;
    result.mass = round_moment(m.weight, 1, mass);
    result.mean_momentum = vector([&](int axis) {
        return round_moment(m.momentum[axis], m.weight, p);
    });
    result.mean_velocity = vector([&](int axis) {
        return round_moment(m.momentum[axis], m.weight * a.significand, p - a.exponent);
    });
    result.velocity_dispersion = vector([&](int axis) {
        return round_moment(m.variance_numerator(axis),
            m.weight * m.weight * a.significand * a.significand,
            2 * (p - a.exponent), true);
    });
    result.velocity_dispersion_3d = result.velocity_dispersion.norm();
    result.angular_momentum_comoving = vector([&](int axis) {
        return round_moment(m.angular_numerator(axis), m.weight * a.significand,
            mass + r + p - a.exponent);
    });
    result.specific_angular_momentum_comoving = vector([&](int axis) {
        return round_moment(m.angular_numerator(axis),
            m.weight * m.weight * a.significand, r + p - a.exponent);
    });
    result.rms_radius_comoving = round_moment(m.radial_square, m.weight, 2 * r, true);
    result.max_radius_comoving = round_moment(m.max_radius_square, 1, 2 * r, true);
    return result;
}

} // namespace hyowon::analysis
