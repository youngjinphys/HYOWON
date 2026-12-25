#ifdef HYOWON_HAS_FFTW_MPI
#include "hyowon/mesh/mpi_fft_backend.hpp"

#include "hyowon/mesh/fftw_planning_record.hpp"
#include "hyowon/mesh/mpi_slab_layout.hpp"
#include "hyowon/runtime/mpi_collective_stage.hpp"
#include "hyowon/runtime/mpi_string_broadcast.hpp"

#include <algorithm>
#include <new>
#include <stdexcept>
#include <utility>

#include <fftw3-mpi.h>
#include <mpi.h>

namespace hyowon::mesh {

MpiFFTBackend::MpiFFTBackend(std::size_t grid_size)
    : n_(grid_size), padded_row_(2 * (grid_size / 2 + 1)) {
    const auto n_real = static_cast<core::Real>(n_);
    norm_factor_ = 1.0 / (n_real * n_real * n_real);
    int rank = 0;
    int size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    FftwPlanningRecord record;
    runtime::run_mpi_stage(size, "FFTW start-up", [&] {
        record.backend = "fftw_mpi";
        record.planner_flags = "FFTW_ESTIMATE";
        record.grid_size = n_;
        record.mpi_rank_count = static_cast<std::size_t>(size);
        record.thread_count = prepare_fftw_planner();
        record.fftw_version = fftw_version;
        record.fftw_libraries_sha256 = fftw_libraries_sha256();
    });
    runtime::require_same_text_on_all_ranks(
        record.fftw_libraries_sha256, size,
        "The MPI ranks use different FFTW libraries");
    // After fftw_init_threads. Only the first call has an effect.
    fftw_mpi_init();

    const auto n = static_cast<ptrdiff_t>(n_);
    ptrdiff_t planes = 0;
    ptrdiff_t start = 0;
    const ptrdiff_t elements = fftw_mpi_local_size_3d(
        n, n, n / 2 + 1, MPI_COMM_WORLD, &planes, &start);
    runtime::run_mpi_stage(size, "FFTW-MPI slab allocation", [&] {
        const auto slab = mpi_slab_layout(n_, rank, size);
        if (static_cast<std::size_t>(planes) != slab.count
            || static_cast<std::size_t>(start) != slab.start) {
            throw std::runtime_error(
                "FFTW-MPI does not give this rank the mesh planes of its particles");
        }
        cell_count_ = slab.count * n_ * n_;
        modes_ = ComplexField(static_cast<std::size_t>(elements));
        storage_.reset(fftw_alloc_real(2 * modes_.size()));
        if (!storage_) throw std::bad_alloc();
        fftw_planning_records().push_back(std::move(record));
    });

    // The destruction of an MPI plan is collective, so a plan that some ranks
    // did not get is left alone.
    const auto agreed = [&](fftw_plan plan) {
        runtime::synchronize_mpi_failure(
            plan == nullptr, size, "FFTW-MPI cannot plan the transforms of this mesh");
        return plan;
    };
    forward_.reset(agreed(fftw_mpi_plan_dft_r2c_3d(
        n, n, n, storage_.get(), fftw_modes(modes_), MPI_COMM_WORLD, FFTW_ESTIMATE)));
    inverse_.reset(agreed(fftw_mpi_plan_dft_c2r_3d(
        n, n, n, fftw_modes(modes_), storage_.get(), MPI_COMM_WORLD, FFTW_ESTIMATE)));
}

void MpiFFTBackend::forward() {
    // Move the rows to their padded places. Beginning with the last one, a row
    // overwrites only rows that have been moved.
    core::Real* const data = storage_.get();
    for (std::size_t row = cell_count_ / n_; row-- > 1;) {
        const core::Real* const compact = data + row * n_;
        std::copy_backward(compact, compact + n_, data + row * padded_row_ + n_);
    }
    fftw_mpi_execute_dft_r2c(forward_.get(), data, fftw_modes(modes_));
}

void MpiFFTBackend::inverse(ComplexField& modes, std::span<core::Real> out) {
    core::Real* const data = storage_.get();
    fftw_mpi_execute_dft_c2r(inverse_.get(), fftw_modes(modes), data);
    for (std::size_t row = 0; row < cell_count_ / n_; ++row) {
        for (std::size_t iz = 0; iz < n_; ++iz) {
            out[row * n_ + iz] = data[row * padded_row_ + iz] * norm_factor_;
        }
    }
}

} // namespace hyowon::mesh
#endif
