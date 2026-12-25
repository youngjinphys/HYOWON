#pragma once

#include <algorithm>
#include <cstddef>

namespace hyowon::mesh {

// The x planes of an N^3 mesh, and the particles in them, that belong to one
// rank. FFTW-MPI gives every rank ceil(N/P) planes until none is left, so the
// last ranks can have none; a build without FFTW-MPI divides the box the same way.
struct MpiSlabLayout {
    std::size_t start{0};
    std::size_t count{0};
};

inline std::size_t mpi_slab_block(std::size_t n, int size) {
    return (n - 1) / static_cast<std::size_t>(size) + 1;
}

inline MpiSlabLayout mpi_slab_layout(std::size_t n, int rank, int size) {
    const std::size_t block = mpi_slab_block(n, size);
    const std::size_t start = std::min(n, block * static_cast<std::size_t>(rank));
    return {start, std::min(block, n - start)};
}

// Refuses a mesh that leaves a rank without a plane.
void require_slab_on_every_rank(std::size_t n, int size);

// Refuses a mesh for which a message of FFTW-MPI, or one mesh plane, would hold
// more numbers than an MPI count can express.
void require_fftw_mpi_message_counts(std::size_t n, int size);

} // namespace hyowon::mesh
