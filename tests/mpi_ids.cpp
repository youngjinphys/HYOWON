#include "hyowon/domain/mpi_global_id_check.hpp"
#include "hyowon/runtime/mpi_collective_stage.hpp"
#include <mpi.h>
#include <cstdint>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) {
    int rank, size, level;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &level);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size < 2 || level < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 2);
    hyowon::runtime::start_mpi_agreements();
    auto check = [](const std::vector<std::uint64_t>& ids, bool reject) {
        bool refused = false;
        try { hyowon::domain::require_globally_unique_particle_ids(ids); }
        catch (const std::invalid_argument&) { refused = true; }
        if (refused != reject) MPI_Abort(MPI_COMM_WORLD, 3);
    };
    using IDs = std::vector<std::uint64_t>;
    check({}, false);
    check(rank ? IDs{} : IDs{1,2}, false);
    check(rank == 0 ? IDs{4,3} : rank == 1 ? IDs{2,1} : IDs{}, false);
    check(rank ? IDs{} : IDs{2,2}, true);
    check(rank ? IDs{UINT64_MAX} : IDs{UINT64_MAX - 1}, size > 2);
    check(rank ? IDs{UINT64_MAX} : IDs{0, UINT64_MAX}, true);
    check(rank ? IDs{} : IDs{1,UINT64_MAX}, false);
    IDs striped;
    // Enough IDs that every rank sends each other rank more than one message.
    const auto stop = 2 * std::uint64_t(size) * std::uint64_t(size)
        * hyowon::domain::global_id_exchange_chunk_records;
    for (std::uint64_t i=rank; i<stop; i+=size) striped.push_back(i);
    check(striped, false);
    if (rank == 1 || rank == 0) striped.push_back(stop+1);
    check(striped, true);
    MPI_Finalize();
}
