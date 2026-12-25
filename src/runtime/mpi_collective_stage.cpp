#include "hyowon/runtime/mpi_collective_stage.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>

#ifdef HYOWON_HAS_MPI
#include <mpi.h>
#endif

namespace hyowon::runtime {
namespace {

#ifdef HYOWON_HAS_MPI
constexpr int no_rank = std::numeric_limits<int>::max();

// The agreements have a communicator of their own. A rank that left a stage
// early can then not be paired with a data reduction of the ranks still in it.
MPI_Comm agreements = MPI_COMM_NULL;
double peer_wait_seconds = 0.0;
// From then on every rank knows the cause and leaves its stages.
bool failure_agreed = false;

// Holds a message without the heap: the failure may be a failed allocation.
using StageMessage = std::array<char, 1024>;

StageMessage describe(const std::exception_ptr& error) noexcept {
    StageMessage text{};
    const auto copy = [&text](const char* message) {
        std::snprintf(text.data(), text.size(), "%s",
                      *message != '\0' ? message : "exception without a message");
    };
    try {
        std::rethrow_exception(error);
    } catch (const std::exception& exception) {
        copy(exception.what());
    } catch (...) {
        copy("unknown exception");
    }
    return text;
}

// One call writes the whole message, because the ranks share stderr. `cause` is
// empty for a condition: the context then states what is wrong.
void print_failure(const char* prefix, const char* context, int rank,
                   const char* cause, const char* rest) noexcept {
    std::fprintf(stderr,
                 *cause == '\0' ? "%s: %s (rank %d)%s%s\n"
                                : "%s: %s failed on rank %d: %s%s\n",
                 prefix, context, rank, cause, rest);
    std::fflush(stderr);
}

[[noreturn]] void end_job(
    const char* context, int rank, const char* cause, const char* reason) noexcept {
    std::array<char, 128> rest{};
    std::snprintf(rest.data(), rest.size(), "\nHYOWON fatal: %s; ending the job", reason);
    print_failure("HYOWON fatal", context, rank, cause, rest.data());
    (void)MPI_Abort(MPI_COMM_WORLD, 1);
    std::abort();
}

// Completes an agreement. A rank without a failure waits for as long as the
// others compute. A failing rank cannot tell whether they will come: after a
// second it reports a failure that is not agreed yet, and after the full wait it
// ends the job. Only the orderly exit is lost if the others would have come later.
void wait_for_peers(
    MPI_Request& request, const char* cause, const char* context, int rank) {
    if (cause == nullptr) {
        MPI_Wait(&request, MPI_STATUS_IGNORE);
        return;
    }
    const double start = MPI_Wtime();
    bool reported = failure_agreed;
    for (;;) {
        int done = 0;
        MPI_Test(&request, &done, MPI_STATUS_IGNORE);
        if (done != 0) return;
        const double waited = MPI_Wtime() - start;
        if (waited > peer_wait_seconds) {
            end_job(context, rank, cause,
                    "the other ranks did not reach the agreement in time");
        }
        if (!reported && waited > 1.0) {
            reported = true;
            std::array<char, 64> rest{};
            std::snprintf(rest.data(), rest.size(),
                          "; waiting up to %.0f s for the other ranks", peer_wait_seconds);
            print_failure("HYOWON", context, rank, cause, rest.data());
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

int stage_number(const char* context) noexcept {
    std::uint32_t hash = 2166136261U;
    for (; *context != '\0'; ++context) {
        hash = (hash ^ static_cast<unsigned char>(*context)) * 16777619U;
    }
    return static_cast<int>(hash >> 1U);
}

// Returns the lowest failing rank, or no_rank. `cause` is null on a rank that
// did not fail. Ends the job when the failure cannot be agreed: the other
// ranks do not come, or they are at the agreement of another stage.
int lowest_failing_rank(const char* cause, const char* context) {
    int rank = 0;
    MPI_Comm_rank(agreements, &rank);
    const int stage = stage_number(context);
    const std::array<int, 3> local{cause != nullptr ? rank : no_rank, stage, -stage};
    std::array<int, 3> lowest{};
    MPI_Request request = MPI_REQUEST_NULL;
    MPI_Iallreduce(local.data(), lowest.data(), 3, MPI_INT, MPI_MIN,
                   agreements, &request);
    wait_for_peers(request, cause, context, rank);

    const int origin = lowest[0];
    if (origin == no_rank) return origin;
    if (lowest[1] != -lowest[2]) {
        if (origin == rank) {
            end_job(context, rank, cause,
                    "the other ranks are at the agreement of another stage");
        }
        MPI_Barrier(agreements); // Until the job ends.
    }
    failure_agreed = true;
    return origin;
}
#endif

} // namespace

void start_mpi_agreements([[maybe_unused]] double wait_seconds) {
#ifdef HYOWON_HAS_MPI
    MPI_Comm_dup(MPI_COMM_WORLD, &agreements);
    peer_wait_seconds = wait_seconds;
#endif
}

int mpi_world_size([[maybe_unused]] bool mpi_enabled) {
    int size = 1;
#ifdef HYOWON_HAS_MPI
    if (mpi_enabled) MPI_Comm_size(MPI_COMM_WORLD, &size);
#endif
    return size;
}

void synchronize_mpi_failure(
    int local_failed,
    int size,
    const char* context) {
    if (size == 1) {
        if (local_failed != 0) throw std::runtime_error(context);
        return;
    }
#ifdef HYOWON_HAS_MPI
    if (lowest_failing_rank(local_failed != 0 ? "" : nullptr, context) != no_rank) {
        throw std::runtime_error(context);
    }
#endif
}

void synchronize_mpi_exception(
    std::exception_ptr local_exception,
    int size,
    [[maybe_unused]] const char* context) {
    if (size == 1) {
        if (local_exception) std::rethrow_exception(local_exception);
        return;
    }
#ifdef HYOWON_HAS_MPI
    StageMessage message{};
    if (local_exception) message = describe(local_exception);
    const int origin = lowest_failing_rank(
        local_exception ? message.data() : nullptr, context);
    if (origin == no_rank) return;

    MPI_Bcast(message.data(), static_cast<int>(message.size()), MPI_CHAR,
              origin, agreements);
    if (local_exception) std::rethrow_exception(local_exception);
    throw std::runtime_error(
        std::string(context) + " failed on rank " + std::to_string(origin)
        + ": " + message.data());
#endif
}

} // namespace hyowon::runtime
