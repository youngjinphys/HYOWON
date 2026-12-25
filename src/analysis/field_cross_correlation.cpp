#include "hyowon/analysis/field_cross_correlation.hpp"

#include "hyowon/analysis/fourier_density_field.hpp"
#include "hyowon/analysis/spectral_numeric.hpp"
#include "hyowon/math/deterministic_sum.hpp"
#include "hyowon/mesh/cic_spectral_window.hpp"
#include "hyowon/mesh/mesh_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <utility>
#include <vector>

namespace hyowon {
namespace analysis {
namespace {

struct FieldCrossAccumulator {
    long double k_sum{0.0L};
    // The shell mean is kept between the represented radii of its modes; see
    // PowerSpectrumAccumulator.
    core::Real k_minimum{std::numeric_limits<core::Real>::max()};
    core::Real k_maximum{0.0};
    long double p_a_sum{0.0L};
    long double p_b_sum{0.0L};
    math::CompensatedSum p_difference_sum;
    math::CompensatedSum p_cross_sum;
    long double p_delta_sum{0.0L};
    std::size_t mode_count{0};
};

// The change of the corrected mode power, taken from the field residual d = b - a
// instead of two rounded powers: (a+d)^2 - a^2 = (2 a + d) d for each real
// component.
core::Real preserved_mode_power_difference(
    core::Real box_size,
    const std::complex<core::Real>& reference_mode,
    const std::complex<core::Real>& residual_mode) {
    const long double ar = reference_mode.real(), ai = reference_mode.imag();
    const long double dr = residual_mode.real(), di = residual_mode.imag();
    return static_cast<core::Real>(detail::box_volume_times(
        box_size, (2.0L * ar + dr) * dr + (2.0L * ai + di) * di));
}

// The two functions below leave the defaults of an undefined metric in place.
void set_correlation(const FieldCrossAccumulator& total, FieldCrossBin& bin) {
    const long double denominator = std::sqrt(total.p_a_sum * total.p_b_sum);
    // A field without power has no mode that could contribute to the cross power.
    if (denominator == 0.0L) return;

    const long double raw = total.p_cross_sum.value() / denominator;
    const long double excess = std::max(0.0L, std::abs(raw) - 1.0L);
    bin.r = static_cast<core::Real>(raw);
    bin.absolute_cauchy_excess = static_cast<core::Real>(excess);
    bin.correlation_defined = true;
}

void set_relative_metrics(const FieldCrossAccumulator& total, FieldCrossBin& bin) {
    if (total.p_a_sum == 0.0L) return;
    bin.delta_p_fraction = static_cast<core::Real>(
        total.p_difference_sum.value() / total.p_a_sum);
    bin.transfer_amplitude_ratio = static_cast<core::Real>(
        std::sqrt(total.p_b_sum / total.p_a_sum));
    bin.e_delta = static_cast<core::Real>(
        std::sqrt(total.p_delta_sum / total.p_a_sum));
    bin.relative_metrics_defined = true;
}

} // namespace

FieldComparisonSummary compare_fields(
    core::Real box_size,
    int mesh_size,
    core::ParticleStore&& reference,
    const core::ParticleStore& candidate,
    const FieldComparisonOptions& options) {
    const detail::PositiveLogBinGrid bin_grid(
        1.0, options.max_radius, options.num_bins);

    const core::Real L = box_size;
    const mesh::MeshGeometry geometry(
        L, static_cast<std::size_t>(mesh_size));
    mesh::FFTBackend fft(geometry);
    const FourierDensityField field_a = FourierDensityBuilder::build(
        reference, options.interlaced, fft);
    reference = core::ParticleStore{};
    const FourierDensityField field_b = FourierDensityBuilder::build(
        candidate, options.interlaced, fft);

    const bool even_mesh = (mesh_size % 2) == 0;
    const std::size_t grid_size = geometry.grid_size();
    const std::size_t nz_complex = grid_size / 2 + 1;
    const std::size_t bin_count = bin_grid.bin_count();

    std::vector<FieldCrossAccumulator> slab_bins(grid_size * bin_count);
    std::vector<math::CompensatedSum> slab_residual_squares(grid_size);
    std::vector<math::CompensatedSum> slab_reference_squares(grid_size);

#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (std::size_t ix = 0; ix < grid_size; ++ix) {
        FieldCrossAccumulator* local = slab_bins.data() + ix * bin_count;
        auto& residual_squares = slab_residual_squares[ix];
        auto& reference_squares = slab_reference_squares[ix];
        const long double cic_x = mesh::cic_window_axis(
            mesh::cic_half_angle(geometry.mode_number(ix), grid_size));
        for (std::size_t iy = 0; iy < grid_size; ++iy) {
            const long double cic_y = mesh::cic_window_axis(
                mesh::cic_half_angle(geometry.mode_number(iy), grid_size));
            for (std::size_t iz = 0; iz < nz_complex; ++iz) {
                const long double cic_z = mesh::cic_window_axis(
                    mesh::cic_half_angle(geometry.mode_number(iz), grid_size));
                const core::Real radius = detail::mode_radius(
                    geometry.mode_number(ix), geometry.mode_number(iy),
                    geometry.mode_number(iz));
                const int bin_index = bin_grid.inclusive_bin_index(radius);
                if (bin_index < 0) continue;
                const core::Real k = detail::wavenumber(radius, L);

                const core::Real window =
                    static_cast<core::Real>(cic_x * cic_y * cic_z);
                const std::size_t index =
                    geometry.complex_index(ix, iy, iz);
                const std::complex<core::Real> a_mode =
                    field_a.modes[index] / window;
                const std::complex<core::Real> b_mode =
                    field_b.modes[index] / window;
                // Difference before the common window correction: separately
                // rounded quotients can collapse distinct adjacent coefficients.
                const std::complex<core::Real> residual =
                    (field_b.modes[index] - field_a.modes[index]) / window;

                const auto p_a = static_cast<core::Real>(
                    detail::box_volume_times_norm(L, a_mode));
                const auto p_b = static_cast<core::Real>(
                    detail::box_volume_times_norm(L, b_mode));
                const core::Real p_difference =
                    preserved_mode_power_difference(L, a_mode, residual);
                const auto p_cross =
                    static_cast<core::Real>(detail::box_volume_times(
                        L,
                        static_cast<long double>(a_mode.real()) * b_mode.real()
                        + static_cast<long double>(a_mode.imag())
                            * b_mode.imag()));
                const auto p_delta = static_cast<core::Real>(
                    detail::box_volume_times_norm(L, residual));
                const std::size_t multiplicity =
                    (iz == 0 || (even_mesh && iz == grid_size / 2)) ? 1U : 2U;
                const long double mult = static_cast<long double>(multiplicity);

                auto& bin = local[static_cast<std::size_t>(bin_index)];
                bin.k_sum += static_cast<long double>(k) * mult;
                bin.k_minimum = std::min(bin.k_minimum, k);
                bin.k_maximum = std::max(bin.k_maximum, k);
                bin.p_a_sum += static_cast<long double>(p_a) * mult;
                bin.p_b_sum += static_cast<long double>(p_b) * mult;
                bin.p_difference_sum.add(
                    static_cast<long double>(p_difference) * mult);
                bin.p_cross_sum.add(
                    static_cast<long double>(p_cross) * mult);
                bin.p_delta_sum +=
                    static_cast<long double>(p_delta) * mult;
                bin.mode_count += multiplicity;

                residual_squares.add(mult * residual.real() * residual.real());
                residual_squares.add(mult * residual.imag() * residual.imag());
                reference_squares.add(mult * a_mode.real() * a_mode.real());
                reference_squares.add(mult * a_mode.imag() * a_mode.imag());
            }
        }
    }

    std::vector<FieldCrossAccumulator> totals(bin_count);
    math::CompensatedSum residual_squares;
    math::CompensatedSum reference_squares;
    for (std::size_t ix = 0; ix < grid_size; ++ix) {
        residual_squares.add(slab_residual_squares[ix]);
        reference_squares.add(slab_reference_squares[ix]);
        const FieldCrossAccumulator* local =
            slab_bins.data() + ix * bin_count;
        for (std::size_t bin_index = 0; bin_index < bin_count; ++bin_index) {
            totals[bin_index].k_sum += local[bin_index].k_sum;
            totals[bin_index].k_minimum = std::min(
                totals[bin_index].k_minimum, local[bin_index].k_minimum);
            totals[bin_index].k_maximum = std::max(
                totals[bin_index].k_maximum, local[bin_index].k_maximum);
            totals[bin_index].p_a_sum += local[bin_index].p_a_sum;
            totals[bin_index].p_b_sum += local[bin_index].p_b_sum;
            totals[bin_index].p_difference_sum.add(
                local[bin_index].p_difference_sum);
            totals[bin_index].p_cross_sum.add(local[bin_index].p_cross_sum);
            totals[bin_index].p_delta_sum += local[bin_index].p_delta_sum;
            totals[bin_index].mode_count += local[bin_index].mode_count;
        }
    }

    std::size_t evaluated_mode_count = 0;
    std::vector<FieldCrossBin> bins(bin_count);
    for (std::size_t bin_index = 0; bin_index < bin_count; ++bin_index) {
        auto& bin = bins[bin_index];
        bin.shell_index = bin_index;
        bin.k_low = detail::wavenumber(bin_grid.edge(bin_index), L);
        bin.k_high = detail::wavenumber(bin_grid.edge(bin_index + 1U), L);

        const auto& total = totals[bin_index];
        if (total.mode_count == 0) continue;
        evaluated_mode_count += total.mode_count;
        const long double count = static_cast<long double>(total.mode_count);
        bin.k_mean = std::clamp(
            static_cast<core::Real>(total.k_sum / count),
            total.k_minimum,
            total.k_maximum);
        bin.p_a = static_cast<core::Real>(total.p_a_sum / count);
        bin.p_b = static_cast<core::Real>(total.p_b_sum / count);
        bin.p_cross = static_cast<core::Real>(total.p_cross_sum.value() / count);
        bin.p_delta = static_cast<core::Real>(total.p_delta_sum / count);
        bin.mode_count = total.mode_count;

        set_relative_metrics(total, bin);
        set_correlation(total, bin);
    }

    const long double evaluated_count =
        static_cast<long double>(evaluated_mode_count);
    const long double raw_residual_rms =
        std::sqrt(residual_squares.value() / evaluated_count);
    const long double raw_reference_rms =
        std::sqrt(reference_squares.value() / evaluated_count);

    FieldComparisonSummary summary;
    summary.bins = std::move(bins);
    summary.residual_rms = static_cast<core::Real>(raw_residual_rms);
    summary.reference_rms = static_cast<core::Real>(raw_reference_rms);
    summary.k_fundamental = detail::wavenumber(1.0, L);
    summary.k_nyquist = detail::wavenumber(
        detail::nyquist_fraction_radius(1.0, mesh_size), L);
    if (summary.reference_rms > 0.0) {
        summary.normalized_residual = static_cast<core::Real>(
            raw_residual_rms / raw_reference_rms);
        summary.normalized_residual_defined = true;
    }
    summary.evaluated_k_max = detail::wavenumber(options.max_radius, L);

    return summary;
}

} // namespace analysis
} // namespace hyowon
