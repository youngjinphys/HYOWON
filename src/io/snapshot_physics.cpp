#include "hyowon/io/snapshot_physics.hpp"
#include "bounded_text_serialization.hpp"

#include <cstdint>
#include <ostream>
#include <string>

namespace hyowon {
namespace io {

std::string snapshot_physics_fingerprint(
    const config::SimulationParameters& config) {
    return detail::render_bounded_text(
        [&](std::ostream& out) {
            out << "snapshot_physics\n";

            detail::KeyValueLines lines{out};
            lines.cosmology_and_box(config);

            const auto& gravity = config.get_gravity();
            lines.string("gravity_solver", gravity.solver);
            lines.flag("gravity_deconvolve_cic", gravity.deconvolve_cic);
            if (gravity.solver == "TreePM") {
                lines.real("gravity_eps", config.eps());
                lines.real("gravity_theta", gravity.theta);
                lines.real("gravity_split_scale_cells", gravity.split_scale_cells);
                lines.real("gravity_r_s", config.r_s());
                lines.real("gravity_r_cut", config.r_cut());
                lines.force_variants(config);
            } else {
                // Pure PM force resolution is defined by the solver, mesh, and CIC policy.
                lines.string(
                    "gravity_force_resolution_model",
                    "pm_mesh_cic_discrete_operator");
            }

            const auto& time = config.get_time();
            lines.real("time_z_start", time.z_start);
            lines.real("time_z_final", time.z_final);
            lines.real("time_delta_ln_a", time.delta_ln_a);
            lines.string("time_step_policy", time.step_policy);

            const auto& ic = config.get_ic();
            lines.string("ic_mode", ic.mode);
            lines.count("ic_lpt_order", static_cast<std::uint64_t>(ic.lpt_order));
            lines.count("ic_seed", ic.seed);
            lines.string("ic_power_spectrum_sha256", ic.power_spectrum_sha256);
            lines.real("ic_power_spectrum_redshift", ic.power_spectrum_redshift);
            lines.string("ic_power_spectrum_fidelity", ic.power_spectrum_fidelity);
            lines.string("ic_snapshot_sha256", config.verified_snapshot_ic_sha256());
            lines.count("ic_mesh_per_dimension", config.ic_mesh_per_dimension());
            // Unspecified support is not serialized; an explicit window changes IC identity.
            if (ic.max_mode_per_axis.has_value()) {
                lines.count("ic_max_mode_per_axis", *ic.max_mode_per_axis);
            }
            lines.string("ic_amplitude_mode", ic.amplitude_mode);
            lines.string("ic_phase_pairing", ic.phase_pairing);

            const auto& output = config.get_output();
            lines.count(
                "snapshot_target_count",
                static_cast<std::uint64_t>(output.snapshot_scale_factors.size()));
            lines.string("snapshot_target_encoding", "indexed_key");
            for (std::size_t index = 0;
                 index < output.snapshot_scale_factors.size();
                 ++index) {
                out << "snapshot_target_" << index << '='
                    << output.snapshot_scale_factors[index] << '\n';
            }

            const auto& runtime = config.get_runtime();
            lines.flag("runtime_mpi_enabled", runtime.mpi_enabled);
        });
}

} // namespace io
} // namespace hyowon
