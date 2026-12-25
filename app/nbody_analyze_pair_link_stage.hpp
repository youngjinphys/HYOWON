#pragma once

#include "hyowon/analysis/analysis_request.hpp"
#include "hyowon/core/particle_store.hpp"
#include "hyowon/halo/fof_membership.hpp"
#include "hyowon/halo/pair_links.hpp"
#include "hyowon/io/analysis_snapshot_reader.hpp"
#include "hyowon/io/snapshot_descriptor.hpp"

#include <filesystem>
#include <vector>

namespace hyowon::app::nbody_analyze {

std::vector<halo::PairLinkHalo> pair_link_halos(
    const std::vector<halo::FoFMembership>& memberships,
    const core::ParticleStore& particles);

// earlier is the snapshot of request.progenitor_snapshot, already matched with
// the later one.
void run_pair_link_stage(
    const analysis::AnalysisRequest& request,
    const io::AnalysisSnapshot& earlier,
    const io::SnapshotDescriptor& later_snapshot,
    const std::vector<halo::PairLinkHalo>& later_candidates,
    const std::filesystem::path& output_directory);

} // namespace hyowon::app::nbody_analyze
