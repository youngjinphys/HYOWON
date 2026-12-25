#pragma once

#include "hyowon/analysis/analysis_request.hpp"
#include "hyowon/core/particle_store.hpp"
#include "hyowon/io/analysis_snapshot_reader.hpp"
#include "hyowon/io/snapshot_descriptor.hpp"

#include <filesystem>

namespace hyowon::app::nbody_analyze {

// cross is null when no field comparison is requested.
void run_field_statistics_stage(
    const analysis::AnalysisRequest& request,
    const io::SnapshotDescriptor& snapshot,
    const io::AnalysisSnapshot* cross,
    const core::ParticleStore& particles,
    const std::filesystem::path& output_directory);

} // namespace hyowon::app::nbody_analyze
