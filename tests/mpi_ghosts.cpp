#include "hyowon/domain/ghost_exchange.hpp"
#include "hyowon/runtime/mpi_collective_stage.hpp"
#include <mpi.h>
#include <cmath>
#include <cstdio>

// Six mesh planes on two ranks. With L/N rounded, the last value below 0.5
// belongs to the second rank. Its separation from 1/3 is just inside 1/6, so
// each rank needs the particle of the other as a ghost. With the radius 0.16
// the particle at 1/3 is too far from the slab of the second rank.
int main(int argc, char** argv) {
    int rank, size, level;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &level);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 2 || level < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 2);
    hyowon::runtime::start_mpi_agreements();
    const double first = 1.0 / 3.0, second = std::nextafter(0.5, 0.0);
    const auto ghosts = [&](double radius) {
        hyowon::core::ParticleStore particles;
        particles.set_uniform_mass(1.0);
        particles.resize(1);
        particles.get_positions_x()[0] = rank ? second : first;
        particles.get_positions_y()[0] = particles.get_positions_z()[0] = 0.5;
        particles.get_ids()[0] = rank;
        hyowon::domain::exchange_ghosts(particles, 1.0, 6, rank, size, radius);
        return particles.num_ghost_particles();
    };
    const bool inside = second - first < 1.0 / 6.0;
    if (!inside || ghosts(1.0 / 6.0) != 1
        || ghosts(0.16) != (rank == 0 ? 1U : 0U)) {
        std::fprintf(stderr, "rank %d: wrong ghost count\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 3);
    }
    MPI_Finalize();
}
