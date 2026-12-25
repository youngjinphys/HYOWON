#pragma once

// Mesh loops shared by the single-process and the distributed PM solver.

#include "hyowon/core/types.hpp"
#include "hyowon/mesh/mesh_field.hpp"
#include "hyowon/mesh/mesh_geometry.hpp"

#include <complex>
#include <cstddef>
#include <span>

namespace hyowon::gravity::detail {

// Replace cell masses by the density contrast (m - M / N_cell) / dx^3.
inline void normalize_density(
    std::span<core::Real> cells,
    core::Real total_mass,
    const mesh::MeshGeometry& geometry) {
    const core::Real n = static_cast<core::Real>(geometry.grid_size());
    const core::Real mean = total_mass / (n * n * n);
    const core::Real dx = geometry.cell_size();
    const core::Real inverse_volume = 1.0 / (dx * dx * dx);
#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (std::size_t index = 0; index < cells.size(); ++index) {
        cells[index] = (cells[index] - mean) * inverse_volume;
    }
}

// Modes -i k phi of the acceleration along `axis`. The Nyquist mode of an even
// mesh has no sign and gives no gradient.
inline void spectral_gradient_modes(
    const mesh::MeshGeometry& geometry,
    int axis,
    const mesh::ComplexField& phi_modes,
    mesh::ComplexField& modes) {
    const std::size_t n = geometry.grid_size();
    const auto wave_number = [&](std::size_t index) {
        return 2 * index == n ? core::Real{0.0} : geometry.k_component(index);
    };
#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (std::size_t local_ix = 0; local_ix < geometry.local_n0(); ++local_ix) {
        const core::Real kx = wave_number(geometry.global_ix(local_ix));
        for (std::size_t iy = 0; iy < n; ++iy) {
            const core::Real ky = wave_number(iy);
            for (std::size_t iz = 0; iz < n / 2 + 1; ++iz) {
                const core::Real k = axis == 0 ? kx : axis == 1 ? ky : wave_number(iz);
                const std::size_t index = geometry.complex_index(local_ix, iy, iz);
                const std::complex<core::Real> phi = phi_modes[index];
                modes[index] = {phi.imag() * k, -phi.real() * k};
            }
        }
    }
}

} // namespace hyowon::gravity::detail
