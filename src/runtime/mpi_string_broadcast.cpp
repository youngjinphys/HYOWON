#include "hyowon/runtime/mpi_string_broadcast.hpp"

#include "hyowon/runtime/mpi_collective_stage.hpp"

#include <cstdint>
#include <string>

#ifdef HYOWON_HAS_MPI
#include <mpi.h>
#endif

namespace hyowon::runtime {

std::string broadcast_string_collective(
    std::string text, [[maybe_unused]] int size, [[maybe_unused]] const char* context) {
#ifdef HYOWON_HAS_MPI
    if (size > 1) {
        auto length = static_cast<std::uint64_t>(text.size());
        MPI_Bcast(&length, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
        run_mpi_stage(size, context, [&] {
            text.resize(static_cast<std::size_t>(length)); // Rank 0 keeps its text.
        });
        // Every text is far shorter than the 2 GiB of one message.
        MPI_Bcast(text.data(), static_cast<int>(length), MPI_CHAR, 0, MPI_COMM_WORLD);
    }
#endif
    return text;
}

void require_same_text_on_all_ranks(
    std::string_view value, int size, const char* requirement) {
    const std::string reference = broadcast_string_collective(
        std::string(value), size, "Comparison of a text between the MPI ranks");
    synchronize_mpi_failure(value != reference, size, requirement);
}

} // namespace hyowon::runtime
