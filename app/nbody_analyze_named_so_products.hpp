#pragma once

#include "hyowon/analysis/analysis_request.hpp"
#include "hyowon/analysis/halo_membership_catalog.hpp"
#include "hyowon/core/particle_store.hpp"
#include "hyowon/halo/standard_so_evaluator.hpp"
#include "hyowon/io/snapshot_descriptor.hpp"

#include <filesystem>
#include <vector>

namespace hyowon::app::nbody_analyze {

void write_standard_so_csv(
    const std::filesystem::path& path,
    const std::vector<halo::StandardSOSeedEvaluation>& evaluations,
    const analysis::AnalysisRequest& request,
    const io::SnapshotDescriptor& snapshot);

// Vmax, spin and shape of the particles inside each SO radius. The same members
// are appended to membership_output.
void write_standard_so_derived_products(
    const std::filesystem::path& path,
    const core::ParticleStore& particles,
    analysis::HaloMembershipCatalogWriter& membership_output,
    const std::vector<halo::StandardSOSeedEvaluation>& evaluations,
    const analysis::AnalysisRequest& request,
    const io::SnapshotDescriptor& snapshot);

} // namespace hyowon::app::nbody_analyze
