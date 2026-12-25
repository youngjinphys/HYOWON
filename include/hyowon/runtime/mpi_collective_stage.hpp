#pragma once

#include <exception>

namespace hyowon::runtime {

// Only the main thread uses MPI, which is started with MPI_THREAD_FUNNELED.

// Create the communicator of the stage agreements below. Collective: every rank
// calls it once, right after MPI starts and before the first agreement. A
// failing rank waits `wait_seconds` for the others; they may still be computing
// or writing a large checkpoint shard.
void start_mpi_agreements(double wait_seconds = 60.0);

// Size of MPI_COMM_WORLD, or 1 for a run that does not use MPI.
int mpi_world_size(bool mpi_enabled);

// Agree on the outcome of a stage before the next collective. `context` names
// the stage and is the same text on every rank. A failing rank rethrows its own
// exception. The other ranks throw a runtime_error that quotes the lowest
// failing rank and its message.
//
// A rank can also leave a stage while the others are still inside it, in the
// agreement of a nested stage or in a data collective that waits for this rank.
// The failing rank then reports its error and ends the job: at once when the
// others are at the agreement of another stage, otherwise after waiting for them.
void synchronize_mpi_exception(
    std::exception_ptr local_exception,
    int size,
    const char* context);

// Run one rank-local stage on every rank and agree on its outcome as above.
template <class Stage>
void run_mpi_stage(int size, const char* context, Stage&& stage) {
    std::exception_ptr failure;
    try {
        stage();
    } catch (...) {
        failure = std::current_exception();
    }
    synchronize_mpi_exception(failure, size, context);
}

// The same for a condition: a nonzero status on any rank makes every rank
// throw a runtime_error with the text of `context`.
void synchronize_mpi_failure(
    int local_failed,
    int size,
    const char* context);

} // namespace hyowon::runtime
