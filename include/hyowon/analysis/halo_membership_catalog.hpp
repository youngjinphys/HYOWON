// HDF5 persistence for analyzer-produced non-FoF membership views. Canonical FoF
// membership is referenced, not duplicated; derived groups own flat member-ID lists.
#pragma once

#include "hyowon/analysis/analysis_request.hpp"
#include "hyowon/core/types.hpp"
#include "hyowon/io/snapshot_descriptor.hpp"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>

namespace hyowon::analysis {

class HaloMembershipCatalogWriter {
public:
    HaloMembershipCatalogWriter(
        const std::filesystem::path& path,
        const AnalysisRequest& request,
        const io::SnapshotDescriptor& snapshot);
    ~HaloMembershipCatalogWriter();

    HaloMembershipCatalogWriter(const HaloMembershipCatalogWriter&) = delete;
    HaloMembershipCatalogWriter& operator=(
        const HaloMembershipCatalogWriter&) = delete;
    HaloMembershipCatalogWriter(HaloMembershipCatalogWriter&&) = delete;
    HaloMembershipCatalogWriter& operator=(
        HaloMembershipCatalogWriter&&) = delete;

    // Every list of member IDs must be in increasing order.
    void append_deblended_density_basin(
        std::size_t candidate_id,
        std::size_t deblended_seed_id,
        core::ParticleId peak_particle_id,
        std::span<const core::ParticleId> member_ids);

    // definition indexes halo::standard_so_mass_requests. An empty span records
    // a crossing that was not resolved.
    void append_geometric_so(
        std::size_t candidate_id,
        std::size_t deblended_seed_id,
        core::ParticleId peak_particle_id,
        std::size_t definition,
        std::span<const core::ParticleId> member_ids);

    void finalize();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hyowon::analysis
