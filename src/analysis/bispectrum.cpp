#include "hyowon/analysis/bispectrum.hpp"

#include "hyowon/analysis/fourier_density_field.hpp"
#include "hyowon/analysis/spectral_numeric.hpp"
#include "hyowon/mesh/cic_spectral_window.hpp"
#include "hyowon/mesh/fft_backend.hpp"
#include "hyowon/mesh/mesh_field.hpp"
#include "hyowon/mesh/mesh_geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace hyowon {
namespace analysis {

namespace {

struct CICModeCorrection {
    core::Real window{0.0};
    core::Real aliased_shot_noise{0.0};
};

CICModeCorrection cic_mode_correction(
    long double ax, long double ay, long double az,
    core::Real shot_noise) {
    return {
        static_cast<core::Real>(mesh::cic_window_axis(ax)
            * mesh::cic_window_axis(ay)
            * mesh::cic_window_axis(az)),
        shot_noise
            * mesh::cic_poisson_alias_axis(ax)
            * mesh::cic_poisson_alias_axis(ay)
            * mesh::cic_poisson_alias_axis(az)};
}

// sum_x f(x) g(x)^2 over the mesh. The slab sums are added in slab order.
long double contract(
    const mesh::RealField& f,
    const mesh::RealField& g,
    std::size_t slabs) {
    const std::size_t slab_size = f.size() / slabs;
    std::vector<long double> partial(slabs, 0.0L);
#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (std::size_t slab = 0; slab < slabs; ++slab) {
        long double sum = 0.0L;
        for (std::size_t index = slab * slab_size;
             index < (slab + 1) * slab_size; ++index) {
            const long double weight = g[index];
            sum += static_cast<long double>(f[index]) * weight * weight;
        }
        partial[slab] = sum;
    }
    return std::accumulate(partial.begin(), partial.end(), 0.0L);
}

} // namespace

std::vector<BispectrumBin> compute_equilateral_bispectrum(
    core::Real box_size,
    int mesh_size,
    const core::ParticleStore& particles,
    const BispectrumOptions& options) {
    if (!particles.get_uniform_mass().has_value()) {
        throw std::invalid_argument(
            "Bispectrum Poisson correction requires uniform particle mass");
    }

    const core::Real L = box_size;
    const core::Real max_radius = detail::nyquist_fraction_radius(
        options.max_k_fraction_nyquist, mesh_size);
    if (!(max_radius > 1.0)) {
        throw std::invalid_argument(
            "--bispectrum-max-k-fraction-nyquist times half of --field-mesh must exceed 1");
    }
    // The same shells as the power spectrum of this range and bin number.
    const detail::PositiveLogBinGrid bin_grid(
        1.0, max_radius, options.num_k_bins);

    const mesh::MeshGeometry geometry(
        L, static_cast<std::size_t>(mesh_size));
    mesh::FFTBackend fft(geometry);
    const FourierDensityField field = FourierDensityBuilder::build(
        particles, false, fft);

    const std::size_t N = geometry.grid_size();
    const std::size_t nzc = N / 2 + 1;
    // Floating conversion of a strictly sub-2/3 support can round onto the
    // forbidden boundary. Enforce 3*abs(mode) < N in integer lattice space as
    // well; division avoids overflow and makes every triad's axis sum < N.
    const std::size_t maximum_axis_mode = (N - 1U) / 3U;
    const auto axis_mode_is_supported = [&](std::size_t index) {
        const std::size_t magnitude = index <= N / 2U ? index : N - index;
        return magnitude <= maximum_axis_mode;
    };
    const long double cells = static_cast<long double>(geometry.real_size());
    const auto shot_noise = static_cast<core::Real>(
        detail::box_volume_times(L, field.mass_square_fraction));

    using Mode = std::array<std::int64_t, 3>;
    const auto correction = [&](const Mode& n) {
        return cic_mode_correction(
            mesh::cic_half_angle(n[0], N), mesh::cic_half_angle(n[1], N),
            mesh::cic_half_angle(n[2], N), shot_noise);
    };

    std::vector<BispectrumBin> bins(bin_grid.bin_count());

    // Each filtered inverse transform is consumed before the next one is built.
    // The indicator field must survive for the k- and P(k)-weighted contractions;
    // every other transform reuses one complex and one real mesh.
    mesh::ComplexField shell_modes(geometry.complex_size());
    mesh::RealField shell_real(geometry.real_size());
    mesh::RealField indicator_real(geometry.real_size());

    for (int bin_index = 0;
         bin_index < options.num_k_bins;
         ++bin_index) {
        // Set output(x) to the inverse transform of value(index, k, n) for the
        // modes n of the shell and zero elsewhere. Returns whether it has modes.
        const auto transform_shell = [&](mesh::RealField& output, const auto& value) {
            std::fill(
                shell_modes.begin(), shell_modes.end(),
                std::complex<core::Real>{0.0, 0.0});
            bool occupied = false;
#ifdef HYOWON_HAS_OPENMP
            #pragma omp parallel for schedule(static) reduction(||:occupied)
#endif
            for (std::size_t ix = 0; ix < N; ++ix) {
                if (!axis_mode_is_supported(ix)) continue;
                const auto nx = geometry.mode_number(ix);
                for (std::size_t iy = 0; iy < N; ++iy) {
                    if (!axis_mode_is_supported(iy)) continue;
                    const auto ny = geometry.mode_number(iy);
                    for (std::size_t iz = 0; iz < nzc; ++iz) {
                        if (!axis_mode_is_supported(iz)) continue;
                        const auto nz = geometry.mode_number(iz);
                        const core::Real radius = detail::mode_radius(nx, ny, nz);
                        if (bin_grid.inclusive_bin_index(radius) != bin_index) continue;
                        const std::size_t index = geometry.complex_index(ix, iy, iz);
                        shell_modes[index] =
                            value(index, detail::wavenumber(radius, L), Mode{nx, ny, nz});
                        occupied = true;
                    }
                }
            }
            if (occupied) fft.inverse(shell_modes, output);
            return occupied;
        };

        if (!transform_shell(
                indicator_real,
                [](std::size_t, core::Real, const Mode&) {
                    return std::complex<core::Real>{1.0, 0.0};
                })) {
            continue;
        }
        const long double sum_indicator3 =
            contract(indicator_real, indicator_real, N);
        const long double triad_estimate = cells * cells * sum_indicator3;
        const long double nearest_triad_count = std::round(triad_estimate);
        // Exact arithmetic would give a non-negative integer. A nearest integer
        // of zero means that no three modes of this shell close a triangle.
        if (nearest_triad_count <= 0.0L) continue;

        transform_shell(
            shell_real,
            [&](std::size_t index, core::Real, const Mode&) {
                return field.modes[index];
            });
        const auto shell_statistic = [&] {
            return detail::box_volume_times(
                L,
                detail::box_volume_times(
                    L, contract(shell_real, shell_real, N) / sum_indicator3));
        };
        const long double b_value = shell_statistic();

        transform_shell(
            shell_real,
            [&](std::size_t index, core::Real, const Mode& n) {
                return field.modes[index] / correction(n).window;
            });
        const long double b_deconvolved = shell_statistic();

        transform_shell(
            shell_real,
            [](std::size_t, core::Real k, const Mode&) {
                return std::complex<core::Real>{k, 0.0};
            });
        const long double mean_k =
            contract(shell_real, indicator_real, N) / sum_indicator3;

        transform_shell(
            shell_real,
            [&](std::size_t index, core::Real, const Mode& n) {
                const auto [window, aliased_shot_noise] = correction(n);
                const long double w2 = static_cast<long double>(window) * window;
                const auto p_mode = static_cast<core::Real>(
                    detail::box_volume_times_norm(L, field.modes[index])
                    - aliased_shot_noise);
                return std::complex<core::Real>{
                    static_cast<core::Real>(p_mode / w2), 0.0};
            });
        const long double triad_weighted_power =
            contract(shell_real, indicator_real, N) / sum_indicator3;

        const long double shot_noise_wide = static_cast<long double>(shot_noise);
        const long double b_shot =
            3.0L * shot_noise_wide * triad_weighted_power
            + shot_noise_wide * shot_noise_wide;

        auto& bin = bins[static_cast<std::size_t>(bin_index)];
        bin.k_mean = static_cast<core::Real>(mean_k);
        bin.B_raw = static_cast<core::Real>(b_value);
        bin.B_corrected = static_cast<core::Real>(b_deconvolved - b_shot);
        bin.closed_triad_count_estimate =
            static_cast<core::Real>(triad_estimate);
        bin.closed_triad_integer_residual = static_cast<core::Real>(
            std::abs(triad_estimate - nearest_triad_count));
    }

    return bins;
}

} // namespace analysis
} // namespace hyowon
