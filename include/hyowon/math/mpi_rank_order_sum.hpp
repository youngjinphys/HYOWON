#pragma once

namespace hyowon::math {

// Collective sum of one value per rank of MPI_COMM_WORLD, whose size is
// `mpi_size`. Every rank adds the values in rank order with Neumaier
// compensation, so that all ranks obtain the same bits. `quantity` names the
// stage in messages.
long double mpi_rank_order_sum(
    long double local_value, int mpi_size, const char* quantity);

} // namespace hyowon::math
