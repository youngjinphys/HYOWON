#include "hyowon/ic/realised_ic_evidence.hpp"

#include "hyowon/analysis/spectral_numeric.hpp"
#include "hyowon/core/loop_failure.hpp"
#include "hyowon/ic/particle_lattice_bandlimit.hpp"
#include "hyowon/io/json_escape.hpp"
#include "hyowon/math/deterministic_sum.hpp"
#include "hyowon/mesh/mesh_geometry.hpp"
#include "hyowon/runtime/thread_policy.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iomanip>
#include <locale>
#include <numbers>
#include <sstream>

namespace hyowon::ic {
namespace {

struct FourierAccumulator {
    math::CompensatedSum k;
    math::CompensatedSum realised;
    math::CompensatedSum target;
    std::size_t modes{0};
};

} // namespace

ExactFourierEvidence summarize_generated_fourier_realisation(
    const config::SimulationParameters& config,
    const LinearPowerSpectrum& power_spectrum,
    const mesh::ComplexField& density_k) {
    const core::Real box_size = config.get_box().L;
    const std::size_t ic_mesh_per_dimension = config.ic_mesh_per_dimension();
    const std::size_t particle_n = static_cast<std::size_t>(config.get_box().N);
    const mesh::MeshGeometry geometry(box_size, ic_mesh_per_dimension);

    ExactFourierEvidence result;
    const core::Real k_min = 2.0 * std::numbers::pi / box_size;
    result.power_normalization = power_spectrum.normalization_diagnostics();
    // Shell i holds the modes with i + 1 <= |n| < i + 2 inside |n| < N/2.
    const std::size_t shell_count = (particle_n + 1U) / 2U - 1U;
    const long double mesh_real =
        static_cast<long double>(ic_mesh_per_dimension);
    const long double n3 = mesh_real * mesh_real * mesh_real;
    // Only generated modes are measured. None is a Nyquist mode of the mesh.
    const std::uint64_t max_mode = config.ic_effective_max_mode_per_axis();
    std::vector<std::size_t> transverse_indices;
    transverse_indices.reserve(ic_mesh_per_dimension);
    for (std::size_t index = 0; index < ic_mesh_per_dimension; ++index) {
        if (std::min(index, ic_mesh_per_dimension - index) <= max_mode) {
            transverse_indices.push_back(index);
        }
    }

    const std::uint64_t n_squared =
        static_cast<std::uint64_t>(particle_n) * particle_n;
    const auto lane_count = static_cast<std::size_t>(std::ceil(std::sqrt(
        static_cast<long double>(transverse_indices.size()))));
    std::vector<std::vector<FourierAccumulator>> lane_accumulators(
        lane_count,
        std::vector<FourierAccumulator>(shell_count));

    // Logical lanes are derived only from the represented grid size, not from
    // runtime thread count. Each lane processes a deterministic strided set of
    // ix slabs and lanes merge in index order, so results remain reproducible
    // while auxiliary memory grows as O(sqrt(N) * N) rather than O(N^2).
    core::LoopFailure failure;
#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel for schedule(static) \
        if(runtime::should_use_host_parallel_team(lane_count))
#endif
    for (std::size_t lane = 0; lane < lane_count; ++lane) {
        failure.run(lane, [&] {
            auto& local = lane_accumulators[lane];
            for (std::size_t slab = lane;
                 slab < transverse_indices.size();
                 slab += lane_count) {
                const std::size_t ix = transverse_indices[slab];
                const std::int64_t nx = geometry.mode_number(ix);
                for (const std::size_t iy : transverse_indices) {
                    const std::int64_t ny = geometry.mode_number(iy);
                    for (std::size_t iz = 0; iz <= max_mode; ++iz) {
                        const std::int64_t nz = geometry.mode_number(iz);
                        const auto radius_squared = static_cast<std::uint64_t>(
                            nx * nx + ny * ny + nz * nz);
                        if (radius_squared == 0U
                            || 4U * radius_squared >= n_squared) {
                            continue;
                        }
                        // The rounded root has the exact integer part for
                        // |n| < 2^26.
                        const auto shell = static_cast<std::size_t>(std::sqrt(
                            static_cast<core::Real>(radius_squared))) - 1U;

                        const std::size_t index =
                            geometry.complex_index(ix, iy, iz);
                        const std::complex<core::Real> mode = density_k[index];
                        // The wavenumber at which RandomField drew the mode
                        // and for which the table's support was checked.
                        const core::Real k = represented_mode_wavenumber(
                            nx, ny, nz, k_min);
                        const core::Real target = power_spectrum.evaluate(k);
                        const long double realised =
                            analysis::detail::box_volume_times_norm(box_size, mode)
                            / (n3 * n3);
                        const std::size_t multiplicity = iz == 0U ? 1U : 2U;
                        auto& accumulator = local[shell];
                        const long double weight =
                            static_cast<long double>(multiplicity);
                        accumulator.k.add(static_cast<long double>(k) * weight);
                        accumulator.realised.add(realised * weight);
                        accumulator.target.add(
                            static_cast<long double>(target) * weight);
                        accumulator.modes += multiplicity;
                    }
                }
            }
        });
    }
    failure.rethrow();

    std::vector<FourierAccumulator> accumulators(shell_count);
    for (std::size_t lane = 0; lane < lane_count; ++lane) {
        for (std::size_t shell = 0; shell < shell_count; ++shell) {
            const auto& partial = lane_accumulators[lane][shell];
            auto& total = accumulators[shell];
            total.k.add(partial.k.value());
            total.realised.add(partial.realised.value());
            total.target.add(partial.target.value());
            total.modes += partial.modes;
        }
    }

    for (std::size_t shell = 0; shell < shell_count; ++shell) {
        const auto& accumulator = accumulators[shell];
        if (accumulator.modes == 0) continue;
        const long double count = static_cast<long double>(accumulator.modes);
        const long double realised_power = accumulator.realised.value() / count;
        const long double target_power = accumulator.target.value() / count;

        RealisedICPowerBin bin;
        bin.shell_index = shell;
        // The arithmetic of represented_mode_wavenumber, so an axial mode on
        // an edge has exactly that k.
        bin.k_low = static_cast<core::Real>(shell + 1U) * k_min;
        bin.k_high = std::min(
            config.k_Nyq(),
            static_cast<core::Real>(shell + 2U) * k_min);
        bin.k_mean = static_cast<core::Real>(accumulator.k.value() / count);
        bin.realised_power = static_cast<core::Real>(realised_power);
        bin.target_power = static_cast<core::Real>(target_power);
        bin.realised_to_target_ratio =
            static_cast<core::Real>(realised_power / target_power);
        bin.mode_count = accumulator.modes;
        result.bins.push_back(bin);
    }
    return result;
}

std::string realised_ic_evidence_json(
    const config::SimulationParameters& config,
    const RealisedICSummary& structural,
    const ExactFourierEvidence& exact) {
    const auto& box = config.get_box();
    const auto& ic = config.get_ic();
    const auto& normalization = exact.power_normalization;

    std::ostringstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.imbue(std::locale::classic());
    out << std::setprecision(17)
        << "{\n"
        << "  \"product_kind\": \"realised_ic_evidence\",\n"
        << "  \"seed\": " << ic.seed << ",\n"
        << "  \"particles_per_dimension\": "
        << box.N << ",\n"
        << "  \"ic_mesh_per_dimension\": "
        << config.ic_mesh_per_dimension() << ",\n"
        << "  \"ic_max_mode_per_axis\": "
        << (ic.max_mode_per_axis ? std::to_string(*ic.max_mode_per_axis) : "null") << ",\n"
        << "  \"ic_effective_max_mode_per_axis\": "
        << config.ic_effective_max_mode_per_axis() << ",\n"
        << "  \"evolution_mesh_per_dimension\": "
        << box.N_mesh << ",\n"
        << "  \"lpt_order\": " << ic.lpt_order << ",\n"
        << "  \"box_size_Mpc_h\": " << box.L << ",\n"
        << "  \"start_redshift\": " << config.get_time().z_start << ",\n"
        << "  \"amplitude_mode\": \""
        << io::json_escape(ic.amplitude_mode) << "\",\n"
        << "  \"phase_pairing\": \""
        << io::json_escape(ic.phase_pairing) << "\",\n"
        << "  \"power_spectrum_file\": \""
        << io::json_escape(ic.power_spectrum_file) << "\",\n"
        << "  \"power_spectrum_sha256\": \""
        << io::json_escape(ic.power_spectrum_sha256) << "\",\n"
        << "  \"structural\": {\n"
        << "    \"particle_count\": " << structural.particle_count << ",\n"
        << "    \"displacement_rms_Mpc_h\": "
        << structural.displacement_rms_Mpc_h << ",\n"
        << "    \"displacement_max_Mpc_h\": "
        << structural.displacement_max_Mpc_h << ",\n"
        << "    \"momentum_rms\": " << structural.momentum_rms << ",\n"
        << "    \"momentum_max\": " << structural.momentum_max << ",\n"
        << "    \"forward_cell_edge_determinant_evaluated_count\": "
        << structural.forward_cell_edge_determinant_evaluated_count << ",\n"
        << "    \"forward_cell_edge_determinant_unevaluable_count\": "
        << structural.forward_cell_edge_determinant_unevaluable_count << ",\n"
        << "    \"forward_cell_edge_determinant_min\": "
        << io::JsonReal{structural.forward_cell_edge_determinant_min} << ",\n"
        << "    \"forward_cell_edge_determinant_max\": "
        << io::JsonReal{structural.forward_cell_edge_determinant_max} << ",\n"
        << "    \"forward_cell_edge_determinant_nonpositive_count\": "
        << structural.forward_cell_edge_determinant_nonpositive_count << "\n"
        << "  },\n"
        << "  \"power_normalization\": {\n"
        << "    \"declared_sigma8_z0\": "
        << normalization.declared_sigma8_z0 << ",\n"
        << "    \"represented_support_sigma8_z0\": "
        << normalization.represented_support_sigma8_z0 << ",\n"
        << "    \"represented_support_relative_difference\": "
        << normalization.represented_support_relative_difference << ",\n"
        << "    \"support_k_min_h_Mpc\": "
        << normalization.support_k_min_h_Mpc << ",\n"
        << "    \"support_k_max_h_Mpc\": "
        << normalization.support_k_max_h_Mpc << "\n"
        << "  },\n"
        << "  \"evaluated_k_max\": " << config.k_Nyq() << ",\n"
        << "  \"shells\": [\n";
    for (std::size_t index = 0; index < exact.bins.size(); ++index) {
        const auto& bin = exact.bins[index];
        out << "    {\"shell_index\": " << bin.shell_index
            << ", \"k_low\": " << bin.k_low
            << ", \"k_high\": " << bin.k_high
            << ", \"k_mean\": " << bin.k_mean
            << ", \"realised_power\": " << bin.realised_power
            << ", \"target_power\": " << bin.target_power
            << ", \"realised_to_target_ratio\": "
            << bin.realised_to_target_ratio
            << ", \"mode_count\": " << bin.mode_count
            << "}" << (index + 1U < exact.bins.size() ? "," : "")
            << '\n';
    }
    out << "  ]\n}\n";
    return out.str();
}

} // namespace hyowon::ic
