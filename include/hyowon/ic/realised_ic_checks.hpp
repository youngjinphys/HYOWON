#pragma once

#include "hyowon/core/types.hpp"

#include <array>
#include <cstddef>
#include <limits>
#include <span>

namespace hyowon {
namespace ic {

// Structural summary of generated initial conditions.
struct RealisedICSummary {
    std::size_t particle_count{0};
    core::Real displacement_rms_Mpc_h{0.0};
    core::Real displacement_max_Mpc_h{0.0};
    core::Real momentum_rms{0.0};
    core::Real momentum_max{0.0};

    // Orientation of the cell edges to the forward neighbours, a discrete lattice
    // observable and not det(I + dPsi/dq). A cell with an ambiguous periodic edge
    // is unevaluable.
    std::size_t forward_cell_edge_determinant_evaluated_count{0};
    std::size_t forward_cell_edge_determinant_unevaluable_count{0};
    // NaN without an evaluated cell.
    core::Real forward_cell_edge_determinant_min{std::numeric_limits<core::Real>::quiet_NaN()};
    core::Real forward_cell_edge_determinant_max{std::numeric_limits<core::Real>::quiet_NaN()};
    std::size_t forward_cell_edge_determinant_nonpositive_count{0};
};

// particles_per_dimension must be at least 3, as every generated IC has: with
// fewer sites the forward neighbour is the site itself or also its backward
// neighbour.
RealisedICSummary summarize_realised_lattice_ic(
    std::size_t particles_per_dimension,
    core::Real box_size_Mpc_h,
    const std::array<std::span<core::Real>, 3>& position,
    const std::array<std::span<core::Real>, 3>& momentum);

} // namespace ic
} // namespace hyowon
