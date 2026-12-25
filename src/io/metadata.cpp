#include "hyowon/io/metadata.hpp"

#include "bounded_text_serialization.hpp"

#include "hyowon/analysis/analysis_resource_policy.hpp"
#include "hyowon/gravity/softening_kernel.hpp"
#include "hyowon/io/json_escape.hpp"
#include "hyowon/io/snapshot_descriptor.hpp"
#include "hyowon/mesh/fftw_planning_record.hpp"

#include <cstdint>
#include <numbers>
#include <ostream>
#include <string_view>
#include <vector>

namespace hyowon {
namespace io {

namespace {

void append_json_string(
    std::ostream& out,
    std::string_view key,
    std::string_view value,
    bool comma = true) {
    out << "\"" << key << "\":\"";
    append_json_escaped(out, value);
    out << "\"";
    if (comma) out << ",";
}

template <typename T>
void append_json_number(
    std::ostream& out,
    std::string_view key,
    T value,
    bool comma = true) {
    out << "\"" << key << "\":" << value;
    if (comma) out << ",";
}

void append_json_bool(
    std::ostream& out,
    std::string_view key,
    bool value) {
    out << "\"" << key << "\":" << (value ? "true" : "false") << ",";
}

void append_json_null(
    std::ostream& out,
    std::string_view key) {
    out << "\"" << key << "\":null,";
}

// An empty string is written as null.
void append_nullable_string(
    std::ostream& out,
    std::string_view key,
    std::string_view value) {
    if (value.empty()) append_json_null(out, key);
    else append_json_string(out, key, value);
}

void append_real_array(
    std::ostream& out,
    std::string_view key,
    const std::vector<core::Real>& values) {
    out << "\"" << key << "\":[";
    for (std::size_t idx = 0; idx < values.size(); ++idx) {
        if (idx != 0) out << ",";
        out << values[idx];
    }
    out << "],";
}

void append_fftw_planning_record(
    std::ostream& out,
    const mesh::FftwPlanningRecord& record) {
    out << "{";
    append_json_string(out, "backend", record.backend);
    append_json_string(out, "planner_flags", record.planner_flags);
    append_json_number(out, "grid_size", record.grid_size);
    append_json_number(out, "thread_count", record.thread_count);
    append_json_number(out, "mpi_rank_count", record.mpi_rank_count);
    append_json_string(out, "fftw_version", record.fftw_version);
    append_json_string(out, "fftw_libraries_sha256", record.fftw_libraries_sha256);
    append_json_string(out, "planner_configuration", record.planner_configuration);
    append_json_string(
        out, "plan_representation_sha256", record.plan_representation_sha256);
    append_json_string(out, "wisdom_path", record.wisdom_path);
    append_json_string(out, "wisdom_sha256", record.wisdom_sha256);
    append_json_string(
        out, "wisdom_publication_outcome", record.wisdom_publication_outcome, false);
    out << "}";
}

void append_fftw_planning_record_array(
    std::ostream& out,
    const std::vector<mesh::FftwPlanningRecord>& records) {
    out << "\"fftw_planning_records\":[";
    for (std::size_t index = 0; index < records.size(); ++index) {
        if (index != 0U) out << ',';
        append_fftw_planning_record(out, records[index]);
    }
    out << "],";
}

void append_optional_number(
    std::ostream& out,
    std::string_view key,
    const std::optional<std::uint64_t>& value) {
    if (value) append_json_number(out, key, *value);
    else append_json_null(out, key);
}

void append_physical_fields(std::ostream& out, const RunMetadata& meta) {
    append_json_number(out, "h", meta.h);
    append_json_number(out, "omega_m", meta.omega_m);
    append_json_number(out, "omega_lambda", meta.omega_lambda);
    append_json_number(out, "omega_b", meta.omega_b);
    append_json_number(out, "sigma8", meta.sigma8);
    append_json_number(out, "n_s", meta.n_s);
    append_json_number(out, "box_size_Mpc_h", meta.box_size_Mpc_h);
    append_json_number(out, "particles_per_dimension", meta.particles_per_dimension);
    append_json_number(out, "pm_mesh_per_dimension", meta.pm_mesh_per_dimension);
    append_json_number(
        out, "ic_mesh_per_dimension", meta.generation.ic_mesh_per_dimension);
    append_optional_number(
        out, "ic_max_mode_per_axis", meta.generation.ic_max_mode_per_axis);
    append_optional_number(
        out, "ic_effective_max_mode_per_axis",
        meta.generation.ic_effective_max_mode_per_axis);
    append_json_number(out, "mean_spacing_Mpc_h", meta.mean_spacing_Mpc_h);
}

void append_build_fields(std::ostream& out, const RunMetadata& meta) {
    append_json_bool(out, "build_openmp_enabled", meta.build_openmp_enabled);
    append_json_bool(out, "build_fftw_threads_enabled", meta.build_fftw_threads_enabled);
    append_json_bool(out, "build_mpi_enabled", meta.build_mpi_enabled);
    append_json_bool(out, "build_fftw_mpi_enabled", meta.build_fftw_mpi_enabled);
}

// What the descriptor of the snapshot gives, and the settings of the analysis.
void append_snapshot_derived_analysis_json(
    std::ostream& out,
    const RunMetadata& meta) {
    out << "{";
    append_json_string(
        out, "product_kind", "snapshot_derived_analysis_metadata");
    append_json_string(out, "lineage", "derived_analysis");
    append_json_string(out, "snapshot_file", meta.snapshot_file);
    append_nullable_string(out, "snapshot_sha256", meta.snapshot_sha256);
    append_physical_fields(out, meta);
    append_json_number(out, "k_nyq", meta.k_nyq);
    append_json_number(out, "softening_Mpc_h", meta.softening_Mpc_h);
    append_json_number(out, "seed", meta.generation.seed);
    append_json_number(out, "lpt_order", meta.generation.lpt_order);
    append_nullable_string(
        out, "power_spectrum_fidelity", meta.generation.power_spectrum_fidelity);
    append_json_string(out, "ic_amplitude_mode", meta.generation.ic_amplitude_mode);
    append_json_string(out, "ic_phase_pairing", meta.generation.ic_phase_pairing);
    append_fftw_planning_record_array(out, meta.fftw_planning_records);
    append_build_fields(out, meta);
    append_json_number(out, "runtime_num_threads", meta.runtime_num_threads, false);
    out << "}";
}

void apply_build_capabilities([[maybe_unused]] RunMetadata& meta) {
#ifdef HYOWON_HAS_OPENMP
    meta.build_openmp_enabled = true;
#endif
#ifdef HYOWON_HAS_FFTW_THREADS
    meta.build_fftw_threads_enabled = true;
#endif
#ifdef HYOWON_HAS_MPI
    meta.build_mpi_enabled = true;
#endif
#ifdef HYOWON_HAS_FFTW_MPI
    meta.build_fftw_mpi_enabled = true;
#endif
}

} // namespace

RunMetadata RunMetadata::from_config(
    const config::SimulationParameters& config,
    bool planning_records_complete,
    const std::optional<std::string>& restart_parent) {
    RunMetadata meta;
    meta.config_file_sha256 = config.config_file_sha256();
    meta.effective_config_sha256 = config.effective_config_sha256();
    meta.admitted_parent_restart_sha256 = restart_parent;

    const auto& c = config.get_cosmology();
    meta.h = c.h;
    meta.omega_m = c.omega_m;
    meta.omega_lambda = c.omega_lambda;
    meta.omega_b = c.omega_b;
    meta.sigma8 = c.sigma8;
    meta.n_s = c.n_s;

    const auto& b = config.get_box();
    meta.box_size_Mpc_h = b.L;
    meta.particles_per_dimension = b.N;
    meta.pm_mesh_per_dimension = b.N_mesh;
    meta.mean_spacing_Mpc_h = config.d_mean();
    meta.particle_mass = config.particle_mass();
    meta.r_s = config.r_s();
    meta.r_cut = config.r_cut();
    meta.k_nyq = config.k_Nyq();

    const auto& g = config.get_gravity();
    meta.solver = g.solver;
    meta.softening_Mpc_h = config.eps();
    meta.theta = g.theta;
    if (config.tree_multipole() != gravity::TreeMultipole::Monopole) {
        meta.tree_multipole = gravity::tree_multipole_name(config.tree_multipole());
    }
    meta.split_scale_cells = g.split_scale_cells;
    meta.deconvolve_cic = g.deconvolve_cic;
    meta.allow_amplified_lattice_images = g.allow_amplified_lattice_images;

    const auto& ic = config.get_ic();
    meta.ic_mode = ic.mode;
    meta.snapshot_file = ic.snapshot_file;
    if (ic.mode == "generate") {
        meta.ic_provenance_status =
            "internal_generation_parameters_and_input_hash_applied";
        meta.ic_generation_parameters_applied = true;
        meta.power_spectrum_file = ic.power_spectrum_file;
        meta.generation = {
            .available = true,
            .seed = ic.seed,
            .ic_mesh_per_dimension = config.ic_mesh_per_dimension(),
            .ic_max_mode_per_axis = ic.max_mode_per_axis,
            .ic_effective_max_mode_per_axis = config.ic_effective_max_mode_per_axis(),
            .lpt_order = ic.lpt_order,
            .power_spectrum_sha256 = ic.power_spectrum_sha256,
            .power_spectrum_redshift = ic.power_spectrum_redshift,
            .power_spectrum_fidelity = ic.power_spectrum_fidelity,
            .ic_amplitude_mode = ic.amplitude_mode,
            .ic_phase_pairing = ic.phase_pairing,
            .ic_lattice_convention = "corner"};
    } else {
        meta.snapshot_sha256 = config.verified_snapshot_ic_sha256();
        const std::string& source_run_metadata_json =
            config.verified_snapshot_ic_run_metadata_json();
        if (!source_run_metadata_json.empty()) {
            meta.generation = read_snapshot_generation_provenance(source_run_metadata_json);
        }
        meta.ic_provenance_status = meta.generation.available
            ? "external_snapshot_bytes_verified_upstream_generation_provenance_inherited"
            : "external_snapshot_bytes_verified_upstream_generation_not_verified";
    }
    meta.treepm_short_range_composition =
        gravity::softening_kernel_composition(config.softening_kernel());

    const auto& t = config.get_time();
    meta.z_start = t.z_start;
    meta.z_final = t.z_final;
    meta.delta_ln_a = t.delta_ln_a;
    meta.step_policy = t.step_policy;

    const auto& output = config.get_output();
    meta.snapshot_scale_factors = output.snapshot_scale_factors;
    meta.output_format = output.format;
    meta.restart_cadence_steps = output.restart_cadence_steps;
    meta.output_root_directory = output.root_directory;
    meta.output_run_label = output.run_label;
    meta.timestamped_run_directory = output.timestamped_run_directory;
    meta.snapshot_batch_particles = output.snapshot_batch_particles;

    const auto& configured_runtime = config.get_runtime();
    meta.runtime_num_threads = configured_runtime.num_threads;
    meta.runtime_mpi_enabled = configured_runtime.mpi_enabled;

    const auto& memory_policy = config.get_memory_policy();
    meta.runtime_ic_scratch_mode = std::string(
        config::scratch_mode_name(memory_policy.ic_scratch_mode));
    meta.runtime_evolution_scratch_mode = std::string(
        config::scratch_mode_name(memory_policy.evolution_scratch_mode));
    meta.runtime_low_memory_checkpoints_requested = memory_policy.low_memory_checkpoints;
    meta.runtime_scratch_directory = memory_policy.scratch_directory;
    meta.fftw_planning_records = mesh::fftw_planning_records();
    meta.fftw_planning_records_complete = planning_records_complete;

    apply_build_capabilities(meta);

    const auto& validation = config.get_validation();
    meta.validation_write_diagnostics = validation.write_diagnostics;
    meta.diagnostics_cadence_steps = validation.cadence_steps;

    return meta;
}

RunMetadata RunMetadata::from_snapshot_analysis(
    const SnapshotDescriptor& descriptor,
    const std::string& snapshot_file,
    const analysis::AnalysisResourcePolicy& resource_policy) {
    RunMetadata meta;
    meta.derived_analysis = true;
    meta.h = descriptor.hubble_param;
    meta.omega_m = descriptor.omega_m;
    meta.omega_lambda = descriptor.omega_lambda;
    meta.omega_b = descriptor.omega_b;
    meta.sigma8 = descriptor.sigma8;
    meta.n_s = descriptor.spectral_index_ns;
    meta.box_size_Mpc_h = descriptor.box_size_Mpc_h;
    meta.particles_per_dimension = descriptor.particles_per_dimension;
    meta.pm_mesh_per_dimension = descriptor.pm_mesh_per_dimension;
    meta.generation = descriptor.generation_provenance;
    meta.mean_spacing_Mpc_h = descriptor.box_size_Mpc_h
        / static_cast<core::Real>(descriptor.particles_per_dimension);
    meta.k_nyq = std::numbers::pi
        * static_cast<core::Real>(descriptor.particles_per_dimension)
        / descriptor.box_size_Mpc_h;
    meta.softening_Mpc_h = descriptor.softening_comoving_Mpc_h;
    meta.snapshot_file = snapshot_file;
    meta.snapshot_sha256 = descriptor.native_snapshot_object_sha256;

    meta.runtime_num_threads =
        static_cast<std::uint64_t>(resource_policy.requested_threads);
    meta.fftw_planning_records = mesh::fftw_planning_records();

    apply_build_capabilities(meta);
    return meta;
}

void RunMetadata::append_json(std::ostream& out) const {
    if (derived_analysis) {
        append_snapshot_derived_analysis_json(out, *this);
        return;
    }

    out << "{";
    append_json_string(out, "product_kind", "run_metadata");
    append_json_string(out, "lineage", "direct_simulation");
    append_physical_fields(out, *this);
    append_json_number(out, "particle_mass", particle_mass);
    append_json_number(out, "r_s", r_s);
    append_json_number(out, "r_cut", r_cut);
    append_json_number(out, "k_nyq", k_nyq);
    append_json_string(out, "solver", solver);
    append_json_number(out, "softening_Mpc_h", softening_Mpc_h);
    append_json_number(out, "theta", theta);
    if (!tree_multipole.empty()) {
        append_json_string(out, "tree_multipole", tree_multipole);
    }
    append_json_number(out, "split_scale_cells", split_scale_cells);
    append_json_bool(out, "deconvolve_cic", deconvolve_cic);
    if (allow_amplified_lattice_images) {
        append_json_bool(out, "allow_amplified_lattice_images", true);
    }
    append_nullable_string(out, "config_file_sha256", config_file_sha256);
    append_nullable_string(out, "effective_config_sha256", effective_config_sha256);
    append_json_bool(
        out, "resumed_from_restart", admitted_parent_restart_sha256.has_value());
    append_nullable_string(
        out,
        "admitted_parent_restart_sha256",
        admitted_parent_restart_sha256.value_or(""));
    append_json_string(out, "ic_mode", ic_mode);
    append_json_string(out, "ic_provenance_status", ic_provenance_status);
    append_json_bool(
        out, "ic_generation_parameters_applied", ic_generation_parameters_applied);
    append_json_number(out, "seed", generation.seed);
    append_json_number(out, "lpt_order", generation.lpt_order);
    append_json_string(out, "power_spectrum_file", power_spectrum_file);
    append_json_string(out, "power_spectrum_sha256", generation.power_spectrum_sha256);
    append_json_number(out, "power_spectrum_redshift", generation.power_spectrum_redshift);
    append_json_string(out, "power_spectrum_fidelity", generation.power_spectrum_fidelity);
    append_json_string(out, "snapshot_file", snapshot_file);
    append_json_string(out, "snapshot_sha256", snapshot_sha256);
    append_json_string(out, "ic_amplitude_mode", generation.ic_amplitude_mode);
    append_json_string(out, "ic_phase_pairing", generation.ic_phase_pairing);
    append_json_string(out, "ic_lattice_convention", generation.ic_lattice_convention);
    append_build_fields(out, *this);
    append_json_string(
        out, "treepm_short_range_composition", treepm_short_range_composition);
    append_json_number(out, "z_start", z_start);
    append_json_number(out, "z_final", z_final);
    append_json_number(out, "delta_ln_a", delta_ln_a);
    append_json_string(out, "step_policy", step_policy);
    append_real_array(out, "snapshot_scale_factors", snapshot_scale_factors);
    append_json_string(out, "output_format", output_format);
    append_json_number(out, "restart_cadence_steps", restart_cadence_steps);
    append_json_string(out, "output_root_directory", output_root_directory);
    append_json_string(out, "output_run_label", output_run_label);
    append_json_bool(
        out, "timestamped_run_directory", timestamped_run_directory);
    append_json_number(
        out, "snapshot_batch_particles", snapshot_batch_particles);
    append_json_number(out, "runtime_num_threads", runtime_num_threads);
    append_json_bool(out, "runtime_mpi_enabled", runtime_mpi_enabled);
    append_json_bool(out, "runtime_low_memory_checkpoints_requested",
                     runtime_low_memory_checkpoints_requested);
    append_json_string(
        out, "runtime_ic_scratch_mode", runtime_ic_scratch_mode);
    append_json_string(
        out, "runtime_evolution_scratch_mode", runtime_evolution_scratch_mode);
    append_json_string(
        out, "runtime_scratch_directory", runtime_scratch_directory);
    append_fftw_planning_record_array(out, fftw_planning_records);
    append_json_bool(
        out,
        "fftw_planning_records_complete",
        fftw_planning_records_complete);
    append_json_bool(
        out, "validation_write_diagnostics", validation_write_diagnostics);
    append_json_number(
        out, "diagnostics_cadence_steps", diagnostics_cadence_steps, false);
    out << "}";
}

std::string RunMetadata::to_json() const {
    return detail::render_bounded_text(
        [this](std::ostream& out) { append_json(out); });
}

} // namespace io
} // namespace hyowon
