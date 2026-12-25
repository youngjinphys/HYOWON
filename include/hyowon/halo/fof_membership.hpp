// FoF returns periodic connected-component membership only; bulk halo properties
// are derived separately from snapshot phase space.
#pragma once

#include "hyowon/core/particle_store.hpp"

#include <cstddef>
#include <vector>

namespace hyowon::halo {

struct FoFMembership {
    std::size_t id{0};
    std::vector<std::size_t> particle_indices;
};

// Components of at least min_particles owned particles, linked up to and
// including linking_length: members in ascending ParticleID order, memberships
// by descending size, then by ascending smallest ParticleID. The positions must
// lie in [0,L)^3 and the ParticleIDs be unique, as the snapshot reader ensures.
std::vector<FoFMembership> find_fof_memberships(
    const core::ParticleStore& particles,
    core::Real box_size,
    core::Real linking_length,
    std::size_t min_particles);

} // namespace hyowon::halo
