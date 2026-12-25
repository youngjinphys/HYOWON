#pragma once

#include "hyowon/core/particle_store.hpp"
#include "hyowon/io/snapshot_descriptor.hpp"
#include "hyowon/io/verified_snapshot_source.hpp"

#include <cstddef>
#include <string>

namespace hyowon::io {

// An open snapshot and its header. The file is hashed before the first read and
// after the last one.
struct AnalysisSnapshot {
    VerifiedSnapshotSource source;
    SnapshotDescriptor descriptor;

    explicit AnalysisSnapshot(const std::string& filename)
        : source(filename), descriptor(read_snapshot_descriptor(source)) {}

    // All particles. A budget of zero is unlimited.
    core::ParticleStore read_particles(std::size_t memory_budget_bytes) const;
};

} // namespace hyowon::io
