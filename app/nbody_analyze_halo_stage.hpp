#pragma once

#include "hyowon/analysis/analysis_request.hpp"
#include "hyowon/core/particle_store.hpp"
#include "hyowon/halo/fof_membership.hpp"
#include "hyowon/halo/pair_links.hpp"
#include "hyowon/io/metadata.hpp"
#include "hyowon/io/snapshot_descriptor.hpp"

#include <filesystem>
#include <vector>

namespace hyowon::app::nbody_analyze {

// The friends-of-friends candidates of one snapshot, as the request defines them.
std::vector<halo::FoFMembership> fof_candidates(
    const analysis::AnalysisRequest& request,
    const io::SnapshotDescriptor& snapshot,
    const core::ParticleStore& particles);

// Writes the requested halo products. Returns the FoF candidates in the form
// of the pair-link product if a progenitor snapshot is requested, and nothing
// otherwise.
std::vector<halo::PairLinkHalo> run_halo_stage(
    const analysis::AnalysisRequest& request,
    const io::SnapshotDescriptor& snapshot,
    const io::RunMetadata& metadata,
    const core::ParticleStore& particles,
    const std::filesystem::path& output_directory);

} // namespace hyowon::app::nbody_analyze
