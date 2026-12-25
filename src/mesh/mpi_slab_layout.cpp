#include "hyowon/mesh/mpi_slab_layout.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace hyowon::mesh {

void require_slab_on_every_rank(std::size_t n, int size) {
    if (mpi_slab_layout(n, size - 1, size).count == 0) {
        throw std::invalid_argument(
            "Mesh " + std::to_string(n) + " cannot be shared by "
            + std::to_string(size) + " MPI ranks: with "
            + std::to_string(mpi_slab_block(n, size))
            + " planes per rank the last rank gets none, and every rank must "
              "own at least one mesh plane");
    }
}

// FFTW-MPI passes the length of a transpose message to MPI as an int without
// checking it. A transform moves data between the x planes and the N*(N/2+1)
// modes of one plane, which the ranks share in blocks of the same kind. Ranks p
// and q exchange 2*planes(p)*modes(q) reals in one direction and
// 2*planes(q)*modes(p) in the other. Rank 0 has the largest share of both and
// rank 1 the next; a rank sends itself nothing.
void require_fftw_mpi_message_counts(std::size_t n, int size) {
    if (size < 2) return;
    constexpr int max_count = std::numeric_limits<int>::max();
    const std::size_t modes = n * (n / 2 + 1);
    const auto message = [&](int planes_of, int modes_of) {
        // Exact near the limit, and without overflow above it.
        return 2.0 * static_cast<double>(mpi_slab_layout(n, planes_of, size).count)
            * static_cast<double>(mpi_slab_layout(modes, modes_of, size).count);
    };
    const double one_mesh_plane = static_cast<double>(n) * static_cast<double>(n);
    if (std::max({message(0, 1), message(1, 0), one_mesh_plane}) > max_count) {
        throw std::overflow_error(
            "The MPI solver cannot use mesh " + std::to_string(n) + " on "
            + std::to_string(size) + " ranks: one message would hold more than "
            + std::to_string(max_count)
            + " reals, the largest MPI count. Use more ranks");
    }
}

} // namespace hyowon::mesh
