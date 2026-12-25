#pragma once

#include "hyowon/core/particle_store.hpp"
#include "hyowon/core/portable_bit_cast.hpp"
#include "hyowon/math/exact_positive_sum.hpp"
#include "hyowon/math/periodic_box.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace hyowon::analysis {

// Differences between two particle states of one epoch, matched by particle ID.
struct PhaseSpaceCrossSummary {
    std::uint64_t particle_count{0};
    core::Real position_rms_mean_spacing{0.0};
    core::Real position_max_mean_spacing{0.0};
    core::Real canonical_momentum_rms_a_km_s{0.0};
    core::Real canonical_momentum_max_a_km_s{0.0};
    core::Real velocity_rms_km_s{0.0};
    core::Real velocity_max_km_s{0.0};
    // The matched positions and momenta have the same binary64 bits. The masses
    // always do, since unequal ones are refused.
    bool exact_binary64_phase_space_equal{false};
};

namespace detail {

inline bool binary64_bits_equal(core::Real lhs, core::Real rhs) noexcept {
    static_assert(sizeof(core::Real) == sizeof(std::uint64_t));
    return core::portable_bit_cast<std::uint64_t>(lhs)
        == core::portable_bit_cast<std::uint64_t>(rhs);
}

struct DifferenceMagnitude {
    core::Real position_mean_spacing{0.0};
    core::Real canonical_momentum_a_km_s{0.0};
};

// x, y, z positions, then x, y, z momenta.
using PhaseSpaceColumns = std::array<std::span<const core::Real>, 6>;

inline PhaseSpaceColumns phase_space_columns(const core::ParticleStore& particles) {
    return {
        particles.get_positions_x(), particles.get_positions_y(), particles.get_positions_z(),
        particles.get_momenta_x(), particles.get_momenta_y(), particles.get_momenta_z()};
}

inline DifferenceMagnitude difference_magnitude(
    const PhaseSpaceColumns& reference,
    std::size_t reference_index,
    const PhaseSpaceColumns& candidate,
    std::size_t candidate_index,
    core::Real box_size,
    core::Real mean_spacing) {
    core::Real d[3];
    core::Real dv[3];
    for (std::size_t axis = 0; axis < 3; ++axis) {
        d[axis] = math::minimum_image_displacement(
            reference[axis][reference_index],
            candidate[axis][candidate_index],
            box_size) / mean_spacing;
        dv[axis] = candidate[axis + 3][candidate_index]
            - reference[axis + 3][reference_index];
    }
    return {
        std::hypot(std::hypot(d[0], d[1]), d[2]),
        std::hypot(std::hypot(dv[0], dv[1]), dv[2])};
}

} // namespace detail

// The two snapshots share the scale factor, the box and particles_per_dimension.
inline PhaseSpaceCrossSummary compare_phase_space_by_stable_id(
    const core::ParticleStore& reference,
    const core::ParticleStore& candidate,
    core::Real scale_factor,
    core::Real box_size_Mpc_h,
    std::uint64_t particles_per_dimension) {
    const std::size_t n = reference.num_owned_particles();
    const core::Real mean_spacing = box_size_Mpc_h
        / static_cast<core::Real>(particles_per_dimension);

    const auto reference_ids = reference.get_ids();
    const auto candidate_ids = candidate.get_ids();
    std::vector<std::size_t> reference_order(n);
    std::iota(
        reference_order.begin(), reference_order.end(), std::size_t{0});
    std::sort(
        reference_order.begin(), reference_order.end(),
        [&](std::size_t lhs, std::size_t rhs) {
            return reference_ids[lhs] < reference_ids[rhs];
        });

    const auto reference_index_for = [&](core::ParticleId id) -> std::size_t {
        const auto iterator = std::lower_bound(
            reference_order.begin(), reference_order.end(), id,
            [&](std::size_t index, core::ParticleId target) {
                return reference_ids[index] < target;
            });
        if (iterator == reference_order.end()
            || reference_ids[*iterator] != id) {
            throw std::invalid_argument(
                "phase-space comparison stable ParticleID sets differ");
        }
        return *iterator;
    };

    const auto reference_columns = detail::phase_space_columns(reference);
    const auto candidate_columns = detail::phase_space_columns(candidate);
    core::Real position_max = 0.0;
    core::Real canonical_momentum_max = 0.0;
    // The sums are exact, so the order of the particles does not matter.
    math::ExactPositiveDoubleSum position_square_sum;
    math::ExactPositiveDoubleSum canonical_momentum_square_sum;
    bool exact_binary64_phase_space_equal = true;
    for (std::size_t candidate_index = 0;
         candidate_index < n;
         ++candidate_index) {
        const std::size_t reference_index =
            reference_index_for(candidate_ids[candidate_index]);
        if (!detail::binary64_bits_equal(
                reference.mass_at(reference_index), candidate.mass_at(candidate_index))) {
            throw std::invalid_argument(
                "phase-space comparison requires exact binary64 particle-mass matches");
        }

        for (std::size_t column = 0; column < 6; ++column) {
            exact_binary64_phase_space_equal = exact_binary64_phase_space_equal
                && detail::binary64_bits_equal(
                    reference_columns[column][reference_index],
                    candidate_columns[column][candidate_index]);
        }

        const auto difference = detail::difference_magnitude(
            reference_columns, reference_index,
            candidate_columns, candidate_index,
            box_size_Mpc_h, mean_spacing);
        position_max =
            std::max(position_max, difference.position_mean_spacing);
        canonical_momentum_max = std::max(
            canonical_momentum_max,
            difference.canonical_momentum_a_km_s);
        position_square_sum.add(
            difference.position_mean_spacing * difference.position_mean_spacing);
        canonical_momentum_square_sum.add(
            difference.canonical_momentum_a_km_s
            * difference.canonical_momentum_a_km_s);
    }

    const auto count = static_cast<core::Real>(n);
    const core::Real position_rms =
        std::sqrt(position_square_sum.value() / count);
    const core::Real canonical_momentum_rms =
        std::sqrt(canonical_momentum_square_sum.value() / count);
    const core::Real velocity_rms = canonical_momentum_rms / scale_factor;
    const core::Real velocity_max = canonical_momentum_max / scale_factor;
    return {
        static_cast<std::uint64_t>(n),
        position_rms,
        position_max,
        canonical_momentum_rms,
        canonical_momentum_max,
        velocity_rms,
        velocity_max,
        exact_binary64_phase_space_equal,
    };
}

} // namespace hyowon::analysis
