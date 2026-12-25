#include "hyowon/analysis/fourier_density_field.hpp"

#include "hyowon/math/deterministic_sum.hpp"
#include "hyowon/mesh/fft_backend.hpp"
#include "hyowon/mesh/mass_assignment.hpp"
#include "hyowon/mesh/mesh_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>
#include <optional>
#include <span>
#include <utility>

namespace hyowon {
namespace analysis {

FourierDensityField FourierDensityBuilder::build(
    const core::ParticleStore& particles,
    bool interlaced,
    mesh::FFTBackend& fft) {
    const mesh::MeshGeometry& geometry = fft.geometry();
    const core::Real mesh_cells = static_cast<core::Real>(geometry.real_size());
    const std::size_t grid = geometry.grid_size();
    const core::Real dx = geometry.cell_size();
    const core::Real shift = 0.5 * dx;
    const std::size_t n = particles.num_owned_particles();
    const auto original_x = particles.get_positions_x().first(n);
    const auto original_y = particles.get_positions_y().first(n);
    const auto original_z = particles.get_positions_z().first(n);

    // Density contrast and weighted Poisson shot noise are invariant under a
    // common rescaling of all particle masses. Choose one positive mass unit,
    // accumulate moments from the exact core::Real ratios that CIC will deposit,
    // and let CIC perform the division at use time. This avoids both absolute
    // mass overflow and an additional O(N_particle) normalized-mass array.
    long double total_weight = n;
    long double square_fraction = 1.0L / n;
    core::Real deposition_mass_unit = 0.0;
    std::span<const core::Real> deposit_masses;
    const std::optional<core::Real> deposit_uniform_mass =
        particles.get_uniform_mass();
    if (deposit_uniform_mass.has_value()) {
        deposition_mass_unit = *deposit_uniform_mass;
    } else {
        deposit_masses = particles.get_masses().first(n);
        deposition_mass_unit = *std::max_element(
            deposit_masses.begin(), deposit_masses.end());
        math::CompensatedSum weight_sum;
        math::CompensatedSum square_sum;
        for (const core::Real mass : deposit_masses) {
            const long double weight = mass / deposition_mass_unit;
            weight_sum.add(weight);
            square_sum.add(weight * weight);
        }
        total_weight = weight_sum.value();
        square_fraction = square_sum.value() / (total_weight * total_weight);
    }
    const auto normalized_mass_sum = static_cast<core::Real>(total_weight);
    const auto mass_square_fraction = static_cast<core::Real>(square_fraction);

    mesh::CICMassAssignment cic(geometry, {}, deposition_mass_unit);

    const core::Real mean_mass_per_cell =
        normalized_mass_sum / mesh_cells;
    const core::Real fft_norm = 1.0 / mesh_cells;
    const std::size_t nz_complex = grid / 2 + 1;

    const auto deposit = [&](core::Real shift) {
        mesh::RealField density(geometry.real_size());
        cic.deposit(
            original_x, original_y, original_z,
            deposit_masses, deposit_uniform_mass,
            density, nullptr, nullptr, shift);
        return density;
    };
    // The density contrast replaces the deposited mass in place.
    const auto transform = [&](mesh::RealField density) {
#ifdef HYOWON_HAS_OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (std::size_t index = 0; index < density.size(); ++index) {
            density[index] = density[index] / mean_mass_per_cell - 1.0;
        }

        mesh::ComplexField modes(geometry.complex_size());
        fft.forward(density, modes);
#ifdef HYOWON_HAS_OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (std::size_t index = 0; index < modes.size(); ++index) {
            modes[index] *= fft_norm;
        }
        return modes;
    };

    mesh::ComplexField modes = transform(deposit(0.0));

    if (interlaced) {
        // Depositing x-shift on the standard grid is equivalent to depositing x
        // on a grid whose origin is shifted by +shift.
        const mesh::ComplexField shifted_modes = transform(deposit(shift));

        const long double phase_per_mode =
            -std::numbers::pi_v<long double> / static_cast<long double>(grid);
#ifdef HYOWON_HAS_OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (std::size_t ix = 0; ix < grid; ++ix) {
            const auto nx = geometry.mode_number(ix);
            for (std::size_t iy = 0; iy < grid; ++iy) {
                const auto ny = geometry.mode_number(iy);
                for (std::size_t iz = 0; iz < nz_complex; ++iz) {
                    const auto nz = geometry.mode_number(iz);
                    const std::size_t index = geometry.complex_index(ix, iy, iz);
                    const long double phase = phase_per_mode
                        * (static_cast<long double>(nx) + ny + nz);
                    const std::complex<core::Real> correction{
                        static_cast<core::Real>(std::cos(phase)),
                        static_cast<core::Real>(std::sin(phase))};
                    modes[index] = 0.5 * (
                        modes[index] + shifted_modes[index] * correction);
                }
            }
        }
    }

    // Mean-density subtraction defines the k=0 mode to be exactly zero. Set it
    // explicitly to prevent a tiny roundoff residual from contaminating field
    // comparison diagnostics.
    modes[geometry.complex_index(0, 0, 0)] = {0.0, 0.0};

    return {mass_square_fraction, std::move(modes)};
}

} // namespace analysis
} // namespace hyowon
