#pragma once

#include "hyowon/core/types.hpp"

#include <cstddef>
#include <span>

namespace hyowon {
namespace domain {

// Largest number of IDs in one message.
inline constexpr std::size_t global_id_exchange_chunk_records = 65536;

// Exact distributed uniqueness check for stable ParticleIDs over MPI_COMM_WORLD.
//
// IDs are hash-partitioned, so equal IDs arrive on the same rank, and a
// duplicate makes every rank fail at the same collective point. They travel in
// Sendrecv rounds of global_id_exchange_chunk_records IDs. In the worst case
// one rank receives every ID.
void require_globally_unique_particle_ids(
    std::span<const core::ParticleId> local_ids);

} // namespace domain
} // namespace hyowon
