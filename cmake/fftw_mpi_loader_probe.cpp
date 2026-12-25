// Take symbol addresses without starting MPI or constructing any scientific state.
// LD_BIND_NOW makes the Linux loader resolve every symbol of each selected DSO
// at start-up, so a combination that cannot be loaded together fails here. It
// does not tell which file the loader chose for a SONAME.
#include <fftw3-mpi.h>
#include <hdf5.h>

int main() {
    auto volatile mpi_fft = &fftw_mpi_init;
    auto volatile serial_fft = &fftw_cleanup;
    auto volatile hdf5 = &H5open;
#ifdef HYOWON_PROBE_FFTW_THREADS
    // Referenced so that an as-needed link keeps the threads library.
    auto volatile threads_fft = &fftw_init_threads;
    if (!threads_fft) return 1;
#endif
    return !mpi_fft || !serial_fft || !hdf5;
}
