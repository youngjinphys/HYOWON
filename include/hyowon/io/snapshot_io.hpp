// Native HDF5 snapshot I/O. The internal p = a v_pec is stored as the peculiar
// velocity. A file with unknown conventions is refused.
#pragma once

#include "hyowon/config/simulation_parameters.hpp"
#include "hyowon/core/particle_store.hpp"
#include "hyowon/io/durable_publication.hpp"

#include <hdf5.h>

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>

namespace hyowon {
namespace io {

struct SnapshotDescriptor;

// Writes one snapshot and gives it its name when it is complete; only then is
// the digest of the file set. Requires the configured N^3 owned particles and
// an epoch within the run; the caller admits masses consistent with the run.
// Explicit per-particle masses are written even when their values are equal.
void write_snapshot(
    const config::SimulationParameters& config,
    const core::ParticleStore& particles,
    core::Real current_a,
    const std::filesystem::path& path,
    ExistingOutput existing = ExistingOutput::Refuse,
    std::string* published_object_sha256_out = nullptr,
    const std::optional<std::string>& restart_parent = std::nullopt);

// Rows [offset, offset + count) of the open snapshot `file`, of which
// `descriptor` holds the header. Checks the datasets before it allocates
// particles, then the values (core::require_admitted_particles) and that no ID
// is repeated among these rows. The caller checks IDs and total mass across
// several ranges and calls verify_unchanged() of its VerifiedSnapshotSource after
// the last one.
core::ParticleStore read_snapshot_particles(
    hid_t file,
    const SnapshotDescriptor& descriptor,
    core::Real box_size,
    std::size_t offset,
    std::size_t count);

} // namespace io
} // namespace hyowon
