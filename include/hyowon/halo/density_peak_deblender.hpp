#pragma once

#include "hyowon/core/particle_store.hpp"
#include "hyowon/halo/fof_membership.hpp"

#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

namespace hyowon::halo {

// Recorded in every product that depends on the deblended basins. A component
// is a set of merged initial basins; its peak is the densest one it holds.
inline constexpr std::string_view peak_saddle_merge_rule =
    "descending_saddle_union_of_basin_components_when_min_endpoint_density_at_least_ratio_times_lower_current_component_peak_density";

struct DensityPeakRecord {
    core::ParticleId peak_particle_id{0};
    std::size_t peak_particle_index{0};
    core::Vec3 position{};
    core::Real density{0.0};
    // Empty for the peak of a retained basin.
    std::optional<core::ParticleId> merged_into_peak_particle_id;
    // Members of a retained basin, in the order of the candidate's members.
    // Empty for a merged peak.
    std::vector<std::size_t> particle_indices;
};

// All initial peaks, in order of the ID of their peak particle. The members of
// the candidate must be in ascending ParticleID order, as find_fof_memberships
// returns them, and more than k_neighbors. merge_ratio is that of a saddle to
// the lower of its two peaks, in [0, 1].
std::vector<DensityPeakRecord> deblend_density_peaks(
    const core::ParticleStore& particles,
    const FoFMembership& candidate,
    core::Real box_size,
    std::size_t k_neighbors,
    core::Real merge_ratio);

} // namespace hyowon::halo
