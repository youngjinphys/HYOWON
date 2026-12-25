#pragma once

#include "hyowon/core/types.hpp"

#include <cstddef>
#include <optional>
#include <span>

namespace hyowon::math {

// The sum of the explicit values, or of uniform_value repeated `count` times,
// over the ranks of MPI_COMM_WORLD, whose size is `mpi_size`. Every term must be
// finite and non-negative. The exact integer sum is rounded to binary64 once, so
// the result does not depend on the order of the terms, on their distribution
// over the ranks or on the MPI reduction.
core::Real exact_nonnegative_sum(
    std::size_t count,
    std::span<const core::Real> explicit_values,
    std::optional<core::Real> uniform_value,
    int mpi_size = 1);

} // namespace hyowon::math
