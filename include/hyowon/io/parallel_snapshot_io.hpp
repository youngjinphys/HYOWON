#pragma once

#include "hyowon/config/simulation_parameters.hpp"
#include "hyowon/core/particle_store.hpp"
#include "hyowon/core/types.hpp"
#include "hyowon/io/run_artifact_layout.hpp"

#include <optional>
#include <string>

namespace hyowon {
namespace io {

// Collective over MPI_COMM_WORLD, only in builds with MPI. Rank 0 alone touches
// the file; the other ranks send their particles in batches, one rank after another.
void write_parallel_snapshot(
    const config::SimulationParameters& config,
    const core::ParticleStore& local_particles,
    core::Real current_a,
    int snapshot_index,
    const RunArtifactLayout& layout,
    const std::optional<std::string>& restart_parent = std::nullopt);

} // namespace io
} // namespace hyowon
