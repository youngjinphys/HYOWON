#include "hyowon/analysis/matter_power_spectrum.hpp"

#include "hyowon/analysis/fourier_density_field.hpp"
#include "hyowon/analysis/spectral_numeric.hpp"
#include "hyowon/mesh/cic_spectral_window.hpp"
#include "hyowon/mesh/mesh_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace hyowon {
namespace analysis {
namespace {

struct PowerSpectrumAccumulator {
    long double k_sum{0.0L};
    // A shell mean lies between the represented radii of its modes. Where
    // long double is binary64, even (4k + k + k)/6 can round below k and put
    // the six fundamental modes under the lower edge of their own shell.
    core::Real k_minimum{std::numeric_limits<core::Real>::max()};
    core::Real k_maximum{0.0};
    long double p_raw_sum{0.0L};
    long double p_corrected_sum{0.0L};
    long double cic_power_deconvolution_factor_sum{0.0L};
    std::size_t mode_count{0};
};

} // namespace

std::vector<PowerSpectrumBin> compute_pk(
    core::Real box_size,
    int mesh_size,
    const core::ParticleStore& particles,
    const PowerSpectrumOptions& options) {
    const bool subtract_shot_noise = options.subtract_shot_noise;
    const bool interlaced = options.interlaced;

    const core::Real L = box_size;
    const core::Real max_radius = detail::nyquist_fraction_radius(
        options.max_k_fraction_nyquist, mesh_size);
    if (!(max_radius > 1.0)) {
        throw std::invalid_argument(
            "--field-max-k-fraction-nyquist times half of --field-mesh must exceed 1");
    }
    // In units of the fundamental wavenumber: the shell of a mode does not
    // depend on the box.
    const detail::PositiveLogBinGrid bin_grid(
        1.0, max_radius, options.num_bins);

    const mesh::MeshGeometry geometry(
        L, static_cast<std::size_t>(mesh_size));
    mesh::FFTBackend fft(geometry);
    const FourierDensityField field = FourierDensityBuilder::build(
        particles, interlaced, fft);

    const auto shot_noise = static_cast<core::Real>(
        detail::box_volume_times(L, field.mass_square_fraction));
    const bool even_mesh = (mesh_size % 2) == 0;
    const std::size_t grid_size = geometry.grid_size();
    const std::size_t nz_complex = grid_size / 2 + 1;
    const std::size_t bin_count = bin_grid.bin_count();

    std::vector<PowerSpectrumAccumulator> slab_bins(grid_size * bin_count);

#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (std::size_t ix = 0; ix < grid_size; ++ix) {
        PowerSpectrumAccumulator* local = slab_bins.data() + ix * bin_count;
        const long double ax = mesh::cic_half_angle(geometry.mode_number(ix), grid_size);
        const core::Real sx_arg = static_cast<core::Real>(ax);
        const long double cic_x = mesh::cic_window_axis(ax);

        for (std::size_t iy = 0; iy < grid_size; ++iy) {
            const long double ay = mesh::cic_half_angle(geometry.mode_number(iy), grid_size);
            const core::Real sy_arg = static_cast<core::Real>(ay);
            const long double cic_y = mesh::cic_window_axis(ay);

            for (std::size_t iz = 0; iz < nz_complex; ++iz) {
                const long double az = mesh::cic_half_angle(geometry.mode_number(iz), grid_size);
                const core::Real sz_arg = static_cast<core::Real>(az);
                const long double cic_z = mesh::cic_window_axis(az);

                const core::Real radius = detail::mode_radius(
                    geometry.mode_number(ix), geometry.mode_number(iy),
                    geometry.mode_number(iz));
                const int bin_index = bin_grid.inclusive_bin_index(radius);
                if (bin_index < 0) continue;
                const core::Real k_mag = detail::wavenumber(radius, L);

                const std::size_t index =
                    geometry.complex_index(ix, iy, iz);
                const auto p_raw = static_cast<core::Real>(
                    detail::box_volume_times_norm(L, field.modes[index]));

                const long double window = cic_x * cic_y * cic_z;
                const auto deconvolution_factor =
                    static_cast<core::Real>(1.0L / (window * window));

                core::Real p_corrected = p_raw;
                if (subtract_shot_noise) {
                    // Poisson noise in a CIC field aliases as
                    // sum_n W^2(k + 2 k_N n). Per axis, with x = k h / 2,
                    //   S(x) = sum_n [sin x / (x + pi n)]^4
                    //        = 1 - (2/3) sin^2 x.
                    // The interlaced field averages two grids displaced by
                    // h/2 on every axis, so image n carries the weight
                    // [1 + (-1)^(nx+ny+nz)] / 2 and its noise is
                    //   P_shot [prod_i S(x_i) + prod_i A(x_i)] / 2,
                    //   P_shot = V sum(m^2) / (sum m)^2  (V/N for equal masses),
                    //   A(x) = sum_n (-1)^n [sin x / (x + pi n)]^4
                    //        = cos x (1 - sin^2 x / 6),
                    // from sum_n (-1)^n / (x + pi n) = 1 / sin x
                    // differentiated three times.
                    const core::Real even_x = mesh::cic_poisson_alias_axis(ax);
                    const core::Real even_y = mesh::cic_poisson_alias_axis(ay);
                    const core::Real even_z = mesh::cic_poisson_alias_axis(az);
                    core::Real aliased_shot_noise;
                    if (interlaced) {
                        const core::Real sin2_x = std::sin(sx_arg) * std::sin(sx_arg);
                        const core::Real sin2_y = std::sin(sy_arg) * std::sin(sy_arg);
                        const core::Real sin2_z = std::sin(sz_arg) * std::sin(sz_arg);
                        const core::Real odd_images =
                            std::cos(sx_arg) * (1.0 - sin2_x / 6.0)
                            * std::cos(sy_arg) * (1.0 - sin2_y / 6.0)
                            * std::cos(sz_arg) * (1.0 - sin2_z / 6.0);
                        aliased_shot_noise = shot_noise
                            * (0.5 * (even_x * even_y * even_z + odd_images));
                    } else {
                        // Single-grid shot noise is multiplied by one axis
                        // factor after another.
                        aliased_shot_noise =
                            shot_noise * even_x * even_y * even_z;
                    }
                    p_corrected = static_cast<core::Real>(
                        detail::box_volume_times_norm(L, field.modes[index])
                        - aliased_shot_noise);
                }
                p_corrected *= deconvolution_factor;

                const std::size_t multiplicity =
                    (iz == 0 || (even_mesh && iz == grid_size / 2)) ? 1U : 2U;
                auto& bin = local[static_cast<std::size_t>(bin_index)];
                const long double mult = static_cast<long double>(multiplicity);
                bin.k_sum += static_cast<long double>(k_mag) * mult;
                bin.k_minimum = std::min(bin.k_minimum, k_mag);
                bin.k_maximum = std::max(bin.k_maximum, k_mag);
                bin.p_raw_sum += static_cast<long double>(p_raw) * mult;
                bin.p_corrected_sum +=
                    static_cast<long double>(p_corrected) * mult;
                bin.cic_power_deconvolution_factor_sum +=
                    static_cast<long double>(deconvolution_factor) * mult;
                bin.mode_count += multiplicity;
            }
        }
    }

    std::vector<PowerSpectrumAccumulator> totals(bin_count);
    for (std::size_t ix = 0; ix < grid_size; ++ix) {
        const PowerSpectrumAccumulator* local =
            slab_bins.data() + ix * bin_count;
        for (std::size_t bin_index = 0; bin_index < bin_count; ++bin_index) {
            totals[bin_index].k_sum += local[bin_index].k_sum;
            totals[bin_index].k_minimum = std::min(
                totals[bin_index].k_minimum, local[bin_index].k_minimum);
            totals[bin_index].k_maximum = std::max(
                totals[bin_index].k_maximum, local[bin_index].k_maximum);
            totals[bin_index].p_raw_sum += local[bin_index].p_raw_sum;
            totals[bin_index].p_corrected_sum +=
                local[bin_index].p_corrected_sum;
            totals[bin_index].cic_power_deconvolution_factor_sum +=
                local[bin_index].cic_power_deconvolution_factor_sum;
            totals[bin_index].mode_count += local[bin_index].mode_count;
        }
    }

    std::vector<PowerSpectrumBin> bins(bin_count);
    for (std::size_t bin_index = 0; bin_index < bin_count; ++bin_index) {
        bins[bin_index].k_low =
            detail::wavenumber(bin_grid.edge(bin_index), L);
        bins[bin_index].k_high =
            detail::wavenumber(bin_grid.edge(bin_index + 1U), L);
        bins[bin_index].shot_noise_reference = shot_noise;

        const auto& total = totals[bin_index];
        if (total.mode_count == 0) continue;
        const long double count = static_cast<long double>(total.mode_count);
        bins[bin_index].k_mean = std::clamp(
            static_cast<core::Real>(total.k_sum / count),
            total.k_minimum,
            total.k_maximum);
        bins[bin_index].p_raw =
            static_cast<core::Real>(total.p_raw_sum / count);
        bins[bin_index].p_corrected =
            static_cast<core::Real>(total.p_corrected_sum / count);
        bins[bin_index].mean_cic_power_deconvolution_factor =
            static_cast<core::Real>(
                total.cic_power_deconvolution_factor_sum / count);
        bins[bin_index].mode_count = total.mode_count;
    }
    return bins;
}

} // namespace analysis
} // namespace hyowon
