#include "hyowon/validation/layzer_irvine_timeline.hpp"

#include "hyowon/io/durable_publication.hpp"
#include "hyowon/io/json_escape.hpp"
#include "hyowon/validation/layzer_irvine_ratio.hpp"

#include <iomanip>
#include <locale>
#include <sstream>

namespace hyowon::validation {
namespace {

void append_work_point(
    std::ostringstream& out,
    const ForceEnergyWorkPoint& point) {
    out << "{\"scale_factor\": " << point.scale_factor
        << ", \"hubble_rate\": " << point.hubble_rate
        << ", \"momentum_force_contraction\": "
        << point.momentum_force_contraction
        << ", \"directional_potential_energy_comoving\": "
        << point.directional_potential_energy_comoving
        << ", \"directional_cic_self_energy_comoving\": "
        << point.directional_cic_self_energy_comoving
        << ", \"power_defect\": " << point.power_defect
        << ", \"power_defect_over_hubble\": "
        << point.power_defect_over_hubble << '}';
}

void append_sample(
    std::ostringstream& out,
    const LayzerIrvineSampleRecord& sample) {
    out << "    {\"step\": " << sample.step
        << ", \"scale_factor_start\": " << sample.scale_factor_start
        << ", \"scale_factor_end\": " << sample.scale_factor_end
        << ", \"delta_ln_a\": " << sample.delta_ln_a
        << ", \"kinetic_energy\": " << sample.kinetic_energy
        << ", \"potential_energy_raw\": " << sample.potential_energy_raw
        << ", \"cic_self_energy\": " << sample.cic_self_energy
        << ", \"potential_energy_pair\": " << sample.potential_energy_pair
        << ", \"initial_energy\": " << sample.initial_energy
        << ", \"source_start\": " << sample.source_start
        << ", \"source\": " << sample.source
        << ", \"integrated_source\": " << sample.integrated_source
        << ", \"residual\": " << sample.residual
        << ", \"ratio\": " << io::JsonReal{sample.ratio}
        << ", \"force_energy_work\": ";
    if (!sample.force_energy_work.has_value()) {
        out << "null";
    } else {
        const auto& work = *sample.force_energy_work;
        const auto integrated_work = static_cast<double>(work.integrated_work.value());
        const auto ratio = [&](double quantity) {
            return io::JsonReal{layzer_irvine_ratio(
                quantity, sample.kinetic_energy, sample.potential_energy_pair)};
        };

        out << "{\"start\": ";
        append_work_point(out, work.start);
        out << ", \"end\": ";
        append_work_point(out, work.end);
        out << ", \"integrated_work\": " << integrated_work
            << ", \"integrated_work_ratio\": " << ratio(integrated_work)
            << ", \"closure_residual\": " << work.closure_residual
            << ", \"closure_ratio\": " << ratio(work.closure_residual) << '}';
    }
    out << '}';
}

} // namespace

void write_layzer_irvine_timeline_atomic(
    std::span<const LayzerIrvineSampleRecord> samples,
    std::uint64_t sample_cadence_steps,
    const std::filesystem::path& path) {
    std::ostringstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.imbue(std::locale::classic());
    out << std::setprecision(17)
        << "{\n"
        << "  \"product_kind\": \"layzer_irvine_timeline\",\n"
        << "  \"potential_energy_convention\": \"raw_mesh_plus_active_short_pair_minus_cic_self\",\n"
        << "  \"force_energy_work_availability\": \"pure_pm_fixed_comoving_kernel_only\",\n"
        << "  \"force_energy_work_timing\": \"synchronized_endpoint_momentum_after_K2\",\n"
        << "  \"force_energy_work_cic_boundary_derivative\": \"selected_cell_one_sided_at_exact_boundary\",\n"
        << "  \"force_energy_ratio_normalization\": \"abs(quantity)/max(abs(T),abs(W_pair));null_if_not_finite\",\n"
        << "  \"sample_cadence_steps\": " << sample_cadence_steps << ",\n"
        << "  \"sample_count\": " << samples.size() << ",\n"
        << "  \"samples\": [";
    for (std::size_t index = 0; index < samples.size(); ++index) {
        if (index == 0) out << '\n';
        else out << ",\n";
        append_sample(out, samples[index]);
    }
    if (!samples.empty()) out << '\n' << "  ";
    out << "]\n}\n";
    io::publish_text(path, out.str(), "Layzer-Irvine timeline");
}

} // namespace hyowon::validation
