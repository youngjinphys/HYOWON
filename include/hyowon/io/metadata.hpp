#pragma once

#include "hyowon/config/simulation_parameters.hpp"
#include "hyowon/core/types.hpp"
#include "hyowon/io/snapshot_descriptor.hpp"
#include "hyowon/mesh/fftw_planning_record.hpp"

#include <cstdint>
#include <iosfwd>
#include <optional>
#include <string>
#include <vector>

namespace hyowon {
namespace analysis {
struct AnalysisResourcePolicy;
}
namespace io {

struct RunMetadata {
    bool derived_analysis{false}; // from_snapshot_analysis, else from_config
    std::string config_file_sha256;
    std::string effective_config_sha256;

    std::optional<std::string> admitted_parent_restart_sha256; // set on a resumed run

    core::Real h{0.0};
    core::Real omega_m{0.0};
    core::Real omega_lambda{0.0};
    core::Real omega_b{0.0};
    core::Real sigma8{0.0};
    core::Real n_s{0.0};

    core::Real box_size_Mpc_h{0.0};
    std::uint64_t particles_per_dimension{0};
    std::uint64_t pm_mesh_per_dimension{0};
    core::Real mean_spacing_Mpc_h{0.0};
    core::Real particle_mass{0.0};
    core::Real r_s{0.0};
    core::Real r_cut{0.0};
    core::Real k_nyq{0.0};

    std::string solver;
    core::Real softening_Mpc_h{0.0};
    core::Real theta{0.0};
    std::string tree_multipole; // written only when not empty
    core::Real split_scale_cells{0.0};
    bool deconvolve_cic{false};
    bool allow_amplified_lattice_images{false}; // written only when true

    std::string ic_mode;
    std::string ic_provenance_status;
    bool ic_generation_parameters_applied{false};
    // Of the configuration or, if known, of the input snapshot.
    SnapshotGenerationProvenance generation;
    std::string power_spectrum_file;
    std::string snapshot_file;
    std::string snapshot_sha256;
    std::string treepm_short_range_composition;

    core::Real z_start{0.0};
    core::Real z_final{0.0};
    core::Real delta_ln_a{0.0};
    std::string step_policy;

    std::vector<core::Real> snapshot_scale_factors;
    std::string output_format;
    std::uint64_t restart_cadence_steps{0};
    std::string output_root_directory;
    std::string output_run_label;
    bool timestamped_run_directory{true};
    std::uint64_t snapshot_batch_particles{0};

    // The settings of the process that writes this record.
    std::uint64_t runtime_num_threads{1};
    bool runtime_mpi_enabled{false};

    // As configured, not as measured.
    std::string runtime_ic_scratch_mode;
    std::string runtime_evolution_scratch_mode;
    bool runtime_low_memory_checkpoints_requested{false};
    std::string runtime_scratch_directory;

    // In the order of planning.
    std::vector<mesh::FftwPlanningRecord> fftw_planning_records;
    bool fftw_planning_records_complete{false};

    bool build_openmp_enabled{false};
    bool build_fftw_threads_enabled{false};
    bool build_mpi_enabled{false};
    bool build_fftw_mpi_enabled{false};
    bool validation_write_diagnostics{false};
    std::uint64_t diagnostics_cadence_steps{1};

    static RunMetadata from_config(
        const config::SimulationParameters& config,
        bool fftw_planning_records_complete,
        const std::optional<std::string>& restart_parent = std::nullopt);

    // For the analysis of a snapshot: what its descriptor gives, and the settings
    // of the analysis.
    static RunMetadata from_snapshot_analysis(
        const SnapshotDescriptor& descriptor,
        const std::string& snapshot_file,
        const analysis::AnalysisResourcePolicy& resource_policy);

    std::string to_json() const;

private:
    void append_json(std::ostream& output) const;
};

} // namespace io
} // namespace hyowon
