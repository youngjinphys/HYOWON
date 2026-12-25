#pragma once

#include "cic_coordinate.hpp"

#include "hyowon/core/types.hpp"
#include "hyowon/math/deterministic_sum.hpp"
#include "hyowon/mesh/mesh_geometry.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <span>

namespace hyowon::mesh::detail {

// The potential of a unit mass deposited on node 0, at the 27 lags
// (lag_x + 1) * 9 + (lag_y + 1) * 3 + (lag_z + 1) with each lag in {-1, 0, 1}.
// Lags whose x plane is not in the slab of `geometry` stay zero.
inline std::array<core::Real, 27> cic_self_kernel(
    const MeshGeometry& geometry, std::span<const core::Real> potential) {
    std::array<core::Real, 27> kernel{};
    std::size_t index = 0;
    for (int lag_x = -1; lag_x <= 1; ++lag_x) {
        const std::size_t ix = geometry.wrap_index(lag_x);
        const bool local = ix >= geometry.local_0_start()
            && ix < geometry.local_0_start() + geometry.local_n0();
        for (int lag_y = -1; lag_y <= 1; ++lag_y) {
            for (int lag_z = -1; lag_z <= 1; ++lag_z, ++index) {
                if (!local) continue;
                kernel[index] = potential[geometry.real_index(
                    ix - geometry.local_0_start(),
                    geometry.wrap_index(lag_y),
                    geometry.wrap_index(lag_z))];
            }
        }
    }
    return kernel;
}

// Comoving energy (1/2) m phi of each particle's CIC cloud in its own mesh
// potential, summed over the particles. With a direction p per particle, the
// sum of the derivatives of these energies along p instead; at a cell boundary
// it is the one-sided derivative of the cell that the deposit selects.
inline core::Accum cic_self_energy_sum(
    const MeshGeometry& geometry,
    const std::array<core::Real, 27>& kernel,
    const std::array<std::span<const core::Real>, 3>& position,
    std::span<const core::Real> masses,
    std::optional<core::Real> uniform_mass,
    const std::array<std::span<const core::Real>, 3>* direction = nullptr) {
    const core::Real dx = geometry.cell_size();
    const CICCoordinateAxis axis(geometry);

    const auto stencil_at = [&](std::size_t index) -> core::Accum {
        // Overlap of the cloud with itself shifted by each lag, per axis, and
        // the derivative of that overlap.
        std::array<std::array<core::Real, 3>, 3> factor{};
        std::array<std::array<core::Real, 3>, 3> derivative{};
        for (std::size_t dim = 0; dim < 3; ++dim) {
            const core::Real offset = axis(position[dim][index]).fraction;
            const core::Real lower = 1.0 - offset;
            factor[dim] = {
                offset * lower,
                lower * lower + offset * offset,
                offset * lower};
            if (direction) {
                const core::Real rate = (*direction)[dim][index] / dx;
                derivative[dim] = {
                    (1.0 - 2.0 * offset) * rate,
                    (4.0 * offset - 2.0) * rate,
                    (1.0 - 2.0 * offset) * rate};
            }
        }

        core::Accum stencil = 0.0;
        for (std::size_t x = 0; x < 3; ++x) {
            for (std::size_t y = 0; y < 3; ++y) {
                for (std::size_t z = 0; z < 3; ++z) {
                    const core::Accum weight = direction
                        ? derivative[0][x] * factor[1][y] * factor[2][z]
                            + factor[0][x] * derivative[1][y] * factor[2][z]
                            + factor[0][x] * factor[1][y] * derivative[2][z]
                        : factor[0][x] * factor[1][y] * factor[2][z];
                    stencil += weight * kernel[x * 9 + y * 3 + z];
                }
            }
        }
        return stencil;
    };

    return math::deterministic_blocked_sum(
        position[0].size(), [&](std::size_t index) {
            const core::Accum mass = uniform_mass ? *uniform_mass : masses[index];
            return 0.5 * mass * mass * stencil_at(index);
        });
}

} // namespace hyowon::mesh::detail
