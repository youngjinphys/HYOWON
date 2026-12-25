#pragma once

#include "hyowon/core/particle_store.hpp"
#include "hyowon/config/simulation_parameters.hpp"

#include <cstddef>

namespace hyowon {
namespace domain {

class DomainDecomposition {
public:
    DomainDecomposition(
        const config::SimulationParameters& config,
        int rank,
        int size);

    // Sends every particle to the rank that owns it, leaving no ghosts and no valid
    // accelerations. With more than one rank the IDs increase on each of them, and
    // stay so. All ranks have the same uniform mass or none, also a rank without
    // particles.
    void partition_domain(core::ParticleStore& local_particles);

    void exchange_ghosts(core::ParticleStore& local_particles,
                         core::Real r_search);

    // For an x in [0, L).
    int owner_rank(core::Real x) const;

private:
    core::Real box_size_{0.0};
    int rank_{0};
    int size_{1};
    std::size_t mesh_size_{0};
    core::Real mesh_cell_size_{0.0};
};

} // namespace domain
} // namespace hyowon
