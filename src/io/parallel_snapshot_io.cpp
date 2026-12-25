#ifdef HYOWON_HAS_MPI
#include "hyowon/io/parallel_snapshot_io.hpp"

#include "hyowon/io/durable_publication.hpp"
#include "hyowon/runtime/mpi_collective_stage.hpp"
#include "snapshot_hdf5.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

#include <mpi.h>

namespace hyowon::io {

void write_parallel_snapshot(
    const config::SimulationParameters& config,
    const core::ParticleStore& local_particles,
    core::Real current_a,
    int snapshot_index,
    const RunArtifactLayout& layout,
    const std::optional<std::string>& restart_parent) {
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const std::size_t batch = detail::snapshot_batch(config);
    const auto uniform_mass = local_particles.get_uniform_mass();
    const std::uint64_t local_count = local_particles.num_owned_particles();
    std::vector<std::uint64_t> counts;
    std::optional<detail::ParticleRows> rows;
    runtime::run_mpi_stage(size, "Distributed snapshot buffers", [&] {
        counts.resize(static_cast<std::size_t>(size));
        rows.emplace(batch, !uniform_mass);
    });
    MPI_Gather(
        &local_count, 1, MPI_UINT64_T, counts.data(), 1, MPI_UINT64_T,
        0, MPI_COMM_WORLD);

    // Rank 0 alone touches the output path. After a failure it skips storage
    // but still receives every batch, so that no sender waits for it.
    std::exception_ptr failure;
    const auto on_root = [&](const auto& action) {
        if (rank != 0 || failure) return;
        try {
            action();
        } catch (...) {
            failure = std::current_exception();
        }
    };
    std::optional<DurablePublication> publication;
    std::optional<detail::SnapshotFile> file;
    on_root([&] {
        if (std::accumulate(counts.begin(), counts.end(), std::uint64_t{0})
            != config.num_particles()) {
            throw std::runtime_error(
                "Distributed snapshot owned-particle count disagrees with configured N^3");
        }
        auto run = RunMetadata::from_config(config, true, restart_parent);
        // The file is shared by all ranks, so records of rank-local FFT plans
        // do not describe it. Only the collective FFTW-MPI records do.
        if (std::erase_if(
                run.fftw_planning_records,
                [](const mesh::FftwPlanningRecord& record) {
                    return record.backend != "fftw_mpi";
                }) != 0) {
            run.fftw_planning_records_complete = false;
        }
        publication.emplace(
            layout.snapshot_path(snapshot_index), "distributed native snapshot publication");
        file.emplace(
            publication->staging_path(), config, run, current_a, uniform_mass.value_or(0.0));
    });

    const auto transfer = [rank](
        auto& values, std::size_t count, MPI_Datatype type, int source) {
        constexpr int tag = 7101;
        if (rank == 0) {
            MPI_Recv(
                values.data(), static_cast<int>(count), type, source, tag,
                MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        } else {
            MPI_Send(
                values.data(), static_cast<int>(count), type, 0, tag, MPI_COMM_WORLD);
        }
    };
    std::size_t offset = 0;
    for (int source = 0; source < size; ++source) {
        if (rank != 0 && rank != source) continue;
        const std::size_t total =
            rank == source ? local_count : counts[static_cast<std::size_t>(source)];
        for (std::size_t begin = 0; begin < total; begin += batch) {
            const std::size_t count = std::min(batch, total - begin);
            if (rank == source) rows->pack(local_particles, current_a, begin, count);
            if (source != 0) {
                transfer(rows->coordinates, 3 * count, MPI_DOUBLE, source);
                transfer(rows->velocities, 3 * count, MPI_DOUBLE, source);
                transfer(rows->ids, count, MPI_UINT64_T, source);
                if (!uniform_mass) transfer(rows->masses, count, MPI_DOUBLE, source);
            }
            on_root([&] { file->write(*rows, offset, count); });
            offset += count;
        }
    }

    runtime::run_mpi_stage(size, "Distributed snapshot publication", [&] {
        on_root([&] { file->flush(); });
        file.reset();
        on_root([&] { publication->publish(); });
        if (failure) std::rethrow_exception(failure);
    });
}

} // namespace hyowon::io
#endif
