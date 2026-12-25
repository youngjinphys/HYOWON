#pragma once

#include "hyowon/config/simulation_parameters.hpp"
#include "hyowon/core/particle_store.hpp"
#include "hyowon/time/leapfrog_integrator.hpp"
#include "hyowon/time/time_stepper.hpp"
#include "hyowon/cosmology/cosmology_model.hpp"
#include "hyowon/cosmology/drift_kick_factors.hpp"
#include "hyowon/domain/domain_decomposition.hpp"
#include "hyowon/gravity/pm_solver.hpp"
#include "hyowon/gravity/treepm_solver.hpp"
#include "hyowon/io/run_artifact_layout.hpp"
#include "hyowon/mesh/mesh_geometry.hpp"
#include "hyowon/runtime/runtime_context.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace hyowon {
namespace runtime {

class SimulationRunner {
public:
    SimulationRunner(
        const config::SimulationParameters& config,
        time::TimeStepper schedule,
        io::RunArtifactLayout artifact_layout,
        const RuntimeContext& runtime_context);

    void initialize();
    void initialize_from_restart(const std::string& filename);
    void run();

    const std::optional<std::string>& restart_parent() const noexcept {
        return restart_parent_;
    }

private:
    // Extremes over the ranks of resident memory, peak resident memory, owned
    // particles and ghost particles.
    struct MemoryTimelineSample {
        std::uint64_t step{0};
        core::Real scale_factor{0.0};
        std::string phase;
        std::uint64_t observed_rank_count{0};
        std::array<std::uint64_t, 4> minima{};
        std::array<std::uint64_t, 4> maxima{};
    };
    // The largest drift of one step so far, and the step that first reached it.
    struct PeakDrift {
        core::Real value;
        core::Real scale_factor;
        std::size_t step;
    };

    config::SimulationParameters config_;
    core::ParticleStore particles_;

    const RuntimeContext& runtime_context_;
    cosmology::CosmologyModel cosmo_model_;
    cosmology::DriftKickIntegrator drift_kick_;
    mesh::MeshGeometry mesh_geom_;
    domain::DomainDecomposition domain_decomp_;
    std::unique_ptr<gravity::PMSolver> pm_solver_;
    mesh::CICDepositWorkspace pm_deposition_workspace_;
    std::unique_ptr<gravity::TreePMSolver> treepm_solver_;
    io::RunArtifactLayout artifact_layout_;

    time::TimeStepper stepper_;
    std::optional<PeakDrift> peak_drift_;
    // Digest of the checkpoint from which the run was resumed.
    std::optional<std::string> restart_parent_;
    // The text of initial_conditions.json, set when the ICs were generated.
    std::optional<std::string> initial_condition_evidence_;
    std::vector<MemoryTimelineSample> memory_samples_;

    void setup_initial_conditions();
    void initialize_force_solver();
    core::Real required_ghost_width() const;
    void write_initial_condition_evidence() const;
    void write_validation_report(
        std::span<const core::Real> force_balance,
        std::optional<core::Real> layzer_irvine_max_ratio) const;
    void write_snapshot_collective(int snapshot_index) const;
    // With diagnostics, the memory of the ranks at the step and scale factor of
    // the particle positions.
    void record_memory_sample(std::string_view phase);
    void write_memory_timeline() const;
};

} // namespace runtime
} // namespace hyowon
