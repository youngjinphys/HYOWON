#include "nbody_analyze_pair_link_stage.hpp"

#include "nbody_analyze_halo_stage.hpp"
#include "nbody_analyze_outputs.hpp"
#include "nbody_analyze_parallel.hpp"

#include "hyowon/math/exact_positive_sum.hpp"

#include <cstddef>

namespace hyowon::app::nbody_analyze {

std::vector<halo::PairLinkHalo> pair_link_halos(
    const std::vector<halo::FoFMembership>& memberships,
    const core::ParticleStore& particles) {
    std::vector<halo::PairLinkHalo> result(memberships.size());
    const auto ids = particles.get_ids();
    parallel_for_indices(memberships.size(), [&](std::size_t halo) {
        const auto& members = memberships[halo].particle_indices;
        math::ExactPositiveDoubleSum mass;
        result[halo].particle_ids.reserve(members.size());
        for (const std::size_t index : members) {
            mass.add(particles.mass_at(index));
            result[halo].particle_ids.push_back(ids[index]);
        }
        result[halo].mass = mass.value();
    });
    return result;
}

void run_pair_link_stage(
    const analysis::AnalysisRequest& request,
    const io::AnalysisSnapshot& earlier,
    const io::SnapshotDescriptor& later_snapshot,
    const std::vector<halo::PairLinkHalo>& later_candidates,
    const std::filesystem::path& output_directory) {
    // The earlier snapshot's particles, memberships and work buffers are
    // released when the lambda returns; only the compact candidates are kept
    // while the links are built and written.
    const auto earlier_candidates = [&] {
        const auto particles =
            earlier.read_particles(request.resource_policy.memory_budget_bytes());
        return pair_link_halos(
            fof_candidates(request, earlier.descriptor, particles),
            particles);
    }();

    write_pair_links_json(
        output_directory / "analysis_pair_links.json",
        halo::link_pair(earlier_candidates, later_candidates),
        request,
        earlier.descriptor,
        later_snapshot);
}

} // namespace hyowon::app::nbody_analyze
