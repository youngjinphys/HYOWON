#pragma once

#include "hyowon/core/particle_store.hpp"
#include "hyowon/core/types.hpp"

#include <cstddef>

namespace hyowon {
namespace domain {

// For positive r_search, replaces the ghost tail with conservatively selected
// remote owned candidates for this rank's periodic x slab (each selected ID
// once per receiving rank). A zero search or single rank clears the ghosts.
// Positions stay in [0,L); consumers apply their interaction criterion.
void exchange_ghosts(
    core::ParticleStore& particles,
    core::Real box_size,
    std::size_t mesh_size,
    int rank,
    int size,
    core::Real r_search);

} // namespace domain
} // namespace hyowon
