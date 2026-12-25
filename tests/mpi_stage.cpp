#include "hyowon/runtime/mpi_collective_stage.hpp"
#include <mpi.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <thread>

// Rank 0 works for two seconds in a stage in which rank 1 has nothing to do
// ("healthy") or fails at once ("failing"). The second argument is the wait of
// a failing rank in seconds. Healthy ranks finish however short it is. After a
// failure every rank reports the error of rank 1 if rank 0 arrives in time;
// otherwise rank 1 ends the job.
int main(int argc, char** argv) {
    int rank, size, level;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &level);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 2 || level < MPI_THREAD_FUNNELED || argc != 3) MPI_Abort(MPI_COMM_WORLD, 2);
    const bool failing = std::string_view(argv[1]) == "failing";
    hyowon::runtime::start_mpi_agreements(std::atof(argv[2]));
    bool reported = false;
    try {
        hyowon::runtime::run_mpi_stage(size, "slow stage", [&] {
            if (rank == 0) std::this_thread::sleep_for(std::chrono::seconds(2));
            else if (failing) throw std::runtime_error("early failure");
        });
    } catch (const std::exception& error) {
        reported = std::string_view(error.what()).find("early failure")
            != std::string_view::npos;
    }
    if (reported != failing) {
        std::fprintf(stderr, "rank %d: wrong outcome of the stage\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 3);
    }
    MPI_Finalize();
}
