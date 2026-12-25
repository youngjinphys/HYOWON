#pragma once

#include <cstddef>

namespace hyowon::runtime {

// True if there is more than one thread and at least one item for each.
bool should_use_host_parallel_team(std::size_t independent_items) noexcept;

// Useful workers for independent items under current OpenMP state, bounded by
// the item count and equal to one in serial builds.
std::size_t host_parallel_worker_capacity(
    std::size_t independent_items) noexcept;

// Sets the OpenMP state of the process and returns the number of threads. A
// request of zero takes all of the capacity, up to the ceiling if that is not
// zero; a positive one is exact.
std::size_t configure_host_threads(
    std::size_t requested_threads,
    std::size_t automatic_capacity_ceiling = 0);

} // namespace hyowon::runtime
