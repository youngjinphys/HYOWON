#pragma once

#include "hyowon/analysis/analysis_request.hpp"
#include "hyowon/core/particle_store.hpp"
#include "hyowon/halo/fof_membership.hpp"
#include "hyowon/io/snapshot_descriptor.hpp"

#include <filesystem>
#include <vector>

namespace hyowon::app::nbody_analyze {

// Splits the FoF candidates at their density peaks, writes the peaks, the
// basins and their members, and measures the standard SO masses around the
// peaks of the basins that are large enough.
void run_deblended_host_stage(
    const analysis::AnalysisRequest& request,
    const io::SnapshotDescriptor& snapshot,
    const core::ParticleStore& particles,
    const std::vector<halo::FoFMembership>& candidates,
    const std::filesystem::path& output_directory);

} // namespace hyowon::app::nbody_analyze
