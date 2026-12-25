#pragma once

#include "hyowon/config/simulation_parameters.hpp"
#include "hyowon/core/particle_store.hpp"
#include "hyowon/domain/domain_decomposition.hpp"

namespace hyowon::ic {

// Reads a native snapshot IC on several ranks. Rank 0 alone opens the file and
// reads bounded row ranges, which are routed to their owner ranks. `particles`
// is set, in ID order, only after the file has been hashed again and the total
// mass, the population and the uniqueness of the IDs have been checked.
void load_snapshot_distributed(
    const config::SimulationParameters& config,
    domain::DomainDecomposition& domain_decomposition,
    core::ParticleStore& particles,
    int rank,
    int size);

} // namespace hyowon::ic
