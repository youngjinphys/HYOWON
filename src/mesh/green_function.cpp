#include "hyowon/mesh/green_function.hpp"
#include "hyowon/cosmology/units.hpp"
#include "hyowon/mesh/cic_spectral_window.hpp"

#include <cmath>
#include <cstdint>
#include <numbers>

namespace hyowon {
namespace mesh {

GreenFunction::GreenFunction(
    const MeshGeometry& geom,
    PMForceMethod method)
    : geom_(geom),
      method_(method),
      laplacian_symbol_1d_(geom.grid_size()),
      assignment_window_1d_(geom.grid_size())
{
    const core::Real inverse_cell = 1.0 / geom_.cell_size();
    const core::Real inverse_cell_squared = inverse_cell * inverse_cell;
    for (std::size_t index = 0; index < geom_.grid_size(); ++index) {
        const std::int64_t mode = geom_.mode_number(index);
        const core::Real sine_half = std::sin(
            std::numbers::pi * static_cast<core::Real>(mode)
            / static_cast<core::Real>(geom_.grid_size()));
        laplacian_symbol_1d_[index] =
            -4.0 * inverse_cell_squared * sine_half * sine_half;

        assignment_window_1d_[index] = static_cast<core::Real>(
            cic_window_axis(cic_half_angle(mode, geom_.grid_size())));
    }
}

core::Real GreenFunction::evaluate_kernel(
    std::size_t ix,
    std::size_t iy,
    std::size_t iz) const noexcept {
    if (ix == 0 && iy == 0 && iz == 0) {
        return 0.0;
    }

    constexpr core::Real four_pi_G = 4.0 * std::numbers::pi * cosmology::units::G;
    core::Real kernel = 0.0;
    if (method_.treepm_long_range()) {
        // Continuum Green function paired with the spectral -ik derivative.
        const core::Real k2 = geom_.k_mag2(ix, iy, iz);
        const core::Real r_s = method_.split_scale;
        kernel = four_pi_G / -k2 * std::exp(-k2 * r_s * r_s);
    } else {
        // -2 sin(theta/2)^2 in the tables instead of cos(theta) - 1 avoids
        // cancellation and is the same discrete Laplacian.
        kernel = four_pi_G
            / (laplacian_symbol_1d_[ix] + laplacian_symbol_1d_[iy] + laplacian_symbol_1d_[iz]);
    }

    if (method_.deconvolve_cic) {
        const core::Real window = assignment_window_1d_[ix]
            * assignment_window_1d_[iy] * assignment_window_1d_[iz];
        kernel /= window * window;
    }
    return kernel;
}

void GreenFunction::apply(ComplexField& field_k) const noexcept {
    const std::size_t N = geom_.grid_size();
    const std::size_t nz_complex = N / 2 + 1;

#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (std::size_t local_ix = 0; local_ix < geom_.local_n0(); ++local_ix) {
        const std::size_t ix = geom_.local_0_start() + local_ix;
        for (std::size_t iy = 0; iy < N; ++iy) {
            for (std::size_t iz = 0; iz < nz_complex; ++iz) {
                field_k[geom_.complex_index(local_ix, iy, iz)] *=
                    evaluate_kernel(ix, iy, iz);
            }
        }
    }
}

} // namespace mesh
} // namespace hyowon
