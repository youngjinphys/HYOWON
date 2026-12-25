#include "hyowon/domain/ghost_exchange.hpp"

#include "hyowon/domain/bounded_migration.hpp"
#include "hyowon/mesh/mpi_slab_layout.hpp"
#include "hyowon/runtime/mpi_collective_stage.hpp"

#include <algorithm>
#include <vector>

namespace hyowon {
namespace domain {

namespace {

#ifdef HYOWON_HAS_MPI
struct SlabInterval {
    int rank{0};
    core::Real lo{0.0};
    core::Real hi{0.0};
};

// A closed x interval that holds every position which
// DomainDecomposition::owner_rank gives to the planes of `rank`. owner_rank
// floors the rounded quotient x/(L/N): an x of plane `start` can lie one
// represented value below the rounded product start*(L/N), but no x of the
// planes before `end` exceeds end*(L/N).
SlabInterval slab_interval(core::Real box_size,
                           std::size_t mesh_size,
                           int rank,
                           int size) {
    const auto layout = mesh::mpi_slab_layout(mesh_size, rank, size);
    const std::size_t end = layout.start + layout.count;
    const core::Real cell_size =
        box_size / static_cast<core::Real>(mesh_size);
    return {
        rank,
        std::nextafter(
            static_cast<core::Real>(layout.start) * cell_size, 0.0),
        end == mesh_size
            ? box_size
            : static_cast<core::Real>(end) * cell_size};
}

// Lower bound of the x separation that the tree walk forms between a point of
// [lo,hi] and a point of `slab`, all in [0,L]. The walk computes it as high-low
// or, across the boundary, as (L-high)+low. Rounding is monotonic, so the same
// operations on the facing ends of the two intervals give no larger value, and
// no pair inside the cutoff is left out.
core::Real periodic_gap_lower(
    core::Real lo,
    core::Real hi,
    const SlabInterval& slab,
    core::Real box_size) {
    if (hi >= slab.lo && slab.hi >= lo) return 0.0;
    return hi < slab.lo
        ? std::min(slab.lo - hi, (box_size - slab.hi) + lo)
        : std::min(lo - slab.hi, (box_size - hi) + slab.lo);
}

std::vector<SlabInterval> candidate_remote_slabs(
    core::Real box_size,
    std::size_t mesh_size,
    int rank,
    int size,
    core::Real r_search) {
    const SlabInterval local = slab_interval(
        box_size, mesh_size, rank, size);
    std::vector<SlabInterval> candidates;
    candidates.reserve(static_cast<std::size_t>(size - 1));
    for (int destination = 0; destination < size; ++destination) {
        // A rank without a plane owns no particle, so it needs no ghost.
        if (destination == rank
            || mesh::mpi_slab_layout(mesh_size, destination, size).count == 0) {
            continue;
        }
        const SlabInterval remote = slab_interval(
            box_size, mesh_size, destination, size);
        if (periodic_gap_lower(local.lo, local.hi, remote, box_size)
            <= r_search) {
            candidates.push_back(remote);
        }
    }
    return candidates;
}
#endif

} // namespace

void exchange_ghosts(
    core::ParticleStore& particles,
    [[maybe_unused]] core::Real box_size,
    [[maybe_unused]] std::size_t mesh_size,
    [[maybe_unused]] int rank,
    int size,
    core::Real r_search) {
    if (size == 1 || r_search == 0.0) {
        particles.clear_ghosts();
        return;
    }

#ifdef HYOWON_HAS_MPI
    const std::size_t owned = particles.num_owned_particles();
    std::vector<RoutedGhostExchangeParticle> routed;
    std::vector<SlabInterval> destinations;
    runtime::run_mpi_stage(size, "Ghost routing preparation", [&] {
        // Precompute candidate slabs, then apply per-particle distances only
        // to those neighbors: O(ranks + N_local*neighbors), without topology or
        // search-radius assumptions.
        destinations = candidate_remote_slabs(
            box_size, mesh_size, rank, size, r_search);

        for (std::size_t i = 0; i < owned; ++i) {
            const core::Real x = particles.get_positions_x()[i];
            for (const SlabInterval& destination : destinations) {
                if (periodic_gap_lower(x, x, destination, box_size)
                    > r_search) {
                    continue;
                }
                routed.push_back({destination.rank, {
                    x,
                    particles.get_positions_y()[i],
                    particles.get_positions_z()[i],
                    particles.mass_at(i),
                    particles.get_ids()[i]}});
            }
        }
        sort_routed(routed);
    });

    auto received = exchange_routed_ghosts_bounded(
        routed, size);
    // Free the sent records before the received ones are stored.
    std::vector<RoutedGhostExchangeParticle>().swap(routed);

    runtime::run_mpi_stage(size, "Ghost publication", [&] {
        // The order of the sources must not depend on the number of ranks.
        std::sort(received.begin(), received.end(), [](const auto& lhs, const auto& rhs) {
            return lhs.id < rhs.id;
        });
        particles.clear_ghosts();
        particles.reserve_ghost_capacity(received.size());
        for (const auto& particle : received) {
            particles.append_ghost_particle(
                core::Vec3{particle.x, particle.y, particle.z},
                particle.mass,
                particle.id);
        }
    });
#endif
}

} // namespace domain
} // namespace hyowon
