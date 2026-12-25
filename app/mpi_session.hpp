// MPI lifetime of the simulator. MPI starts before the configuration is read,
// so that all ranks can agree on refusing it.
#pragma once

#ifdef HYOWON_HAS_MPI
#include <mpi.h>
#endif

#include "hyowon/runtime/mpi_collective_stage.hpp"

#include <cstdio>
#include <cstdlib>

namespace hyowon::app {

class MpiSession {
public:
    MpiSession() {
#ifdef HYOWON_HAS_MPI
#if defined(OPEN_MPI) && defined(__APPLE__)
        // Open MPI reads the rest of a TCP fragment and its 30 KiB receive cache
        // with one readv(). At the default fragment of 2^31 - 1024 bytes the two
        // can exceed INT_MAX, which macOS refuses, and a message of 2 GiB or more
        // can end the job. A value of the user or of mpirun --mca stays.
        ::setenv("OMPI_MCA_btl_tcp_rdma_pipeline_frag_size", "1073741824", 0);
#endif
        int provided = MPI_THREAD_SINGLE;
        MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &provided);
        // An MPI error can be seen by one rank only, which has no way to tell
        // the others. The whole job ends at the failing call instead, so the
        // status that MPI functions return is not checked anywhere.
        MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_ARE_FATAL);
        if (provided < MPI_THREAD_FUNNELED) {
            std::fputs("HYOWON fatal: the MPI library does not provide "
                       "MPI_THREAD_FUNNELED\n", stderr);
            end_job();
        }
        MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
        MPI_Comm_size(MPI_COMM_WORLD, &size_);
        // The versions from 0.0.3 to 0.1.2 start with this reduction of 0 or 1.
        // Their later calls do not match those below, and the job would hang.
        const int this_version = -1;
        int older_version = -1;
        MPI_Allreduce(&this_version, &older_version, 1, MPI_INT, MPI_MAX,
                      MPI_COMM_WORLD);
        if (older_version >= 0) {
            std::fputs("HYOWON fatal: another rank runs an older version of "
                       "HYOWON\n", stderr);
            end_job();
        }
        runtime::start_mpi_agreements();
#endif
    }

    ~MpiSession() {
#ifdef HYOWON_HAS_MPI
        MPI_Finalize();
#endif
    }

    MpiSession(const MpiSession&) = delete;
    MpiSession& operator=(const MpiSession&) = delete;

    int rank() const noexcept { return rank_; }
    int size() const noexcept { return size_; }

    [[noreturn]] void end_job() const noexcept {
#ifdef HYOWON_HAS_MPI
        (void)MPI_Abort(MPI_COMM_WORLD, 1);
#endif
        std::abort();
    }

private:
    int rank_{0};
    int size_{1};
};

} // namespace hyowon::app
