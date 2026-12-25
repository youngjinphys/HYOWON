#pragma once

#include "hyowon/config/simulation_parameters.hpp"
#include "hyowon/core/particle_store.hpp"
#include "hyowon/io/hdf5_objects.hpp"
#include "hyowon/io/metadata.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

// Shared by the serial and the MPI writer of native snapshots.
namespace hyowon::io::detail {

// Rows per write and, in MPI runs, per message. More only take memory.
inline std::size_t snapshot_batch(const config::SimulationParameters& config) {
    return std::min<std::uint64_t>(config.get_output().snapshot_batch_particles, 1U << 16);
}

// Consecutive rows of /PartType1, as the file holds them.
struct ParticleRows {
    std::vector<core::Real> coordinates;
    std::vector<core::Real> velocities;
    std::vector<core::ParticleId> ids;
    std::vector<core::Real> masses; // empty for a uniform mass

    ParticleRows(std::size_t capacity, bool explicit_masses);

    // The owned particles [begin, begin + count) with their velocities p/a.
    void pack(
        const core::ParticleStore& particles, core::Real current_a,
        std::size_t begin, std::size_t count);
};

// A new snapshot file with all its attributes and its datasets.
class SnapshotFile {
public:
    // A uniform mass of zero means that the file holds a mass for each particle.
    SnapshotFile(
        const std::filesystem::path& path,
        const config::SimulationParameters& config,
        const RunMetadata& run,
        core::Real current_a,
        core::Real uniform_mass);

    void write(const ParticleRows& rows, std::size_t offset, std::size_t count);

    // Reports what no write has reported; the publication observes a failed close.
    void flush();

private:
    H5FileHandle file_; // closed last
    H5DatasetHandle coordinates_;
    H5DatasetHandle velocities_;
    H5DatasetHandle ids_;
    H5DatasetHandle masses_;
};

} // namespace hyowon::io::detail
