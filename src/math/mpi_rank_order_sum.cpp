#include "hyowon/math/mpi_rank_order_sum.hpp"

#include "hyowon/math/deterministic_sum.hpp"
#include "hyowon/runtime/mpi_collective_stage.hpp"

#include <cstddef>
#include <vector>

#ifdef HYOWON_HAS_MPI
#include <mpi.h>
#endif

namespace hyowon::math {

long double mpi_rank_order_sum(
    long double local_value, int mpi_size, const char* quantity) {
    std::vector<long double> values;
    runtime::run_mpi_stage(mpi_size, quantity, [&] {
        values.assign(static_cast<std::size_t>(mpi_size), local_value);
    });
#ifdef HYOWON_HAS_MPI
    if (mpi_size > 1) {
        MPI_Allgather(
            &local_value, 1, MPI_LONG_DOUBLE,
            values.data(), 1, MPI_LONG_DOUBLE, MPI_COMM_WORLD);
    }
#endif
    CompensatedSum sum;
    for (const long double value : values) sum.add(value);
    return sum.value();
}

} // namespace hyowon::math
