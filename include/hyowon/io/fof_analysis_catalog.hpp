// One HDF5 catalog stores stable-ID connectivity in /FoFMembership and
// snapshot-derived quantities in /HaloDerivedProperties. The property group
// binds the exact membership group path.
#pragma once

#include "hyowon/analysis/halo_derived_properties.hpp"
#include "hyowon/core/particle_store.hpp"
#include "hyowon/halo/fof_membership.hpp"
#include "hyowon/io/metadata.hpp"

#include <cstdint>
#include <span>
#include <string>

namespace hyowon::io {

// Persist stable IDs rather than transient ParticleStore indices. The caller
// passes the result of find_fof_memberships and, row by row, what
// HaloDerivedPropertyAnalyzer::compute returned for it; nothing is re-checked.
// The file is new, and this returns only after it and its parent directory have
// been synchronized.
void write_fof_analysis_catalog(
    const std::string& filename,
    std::span<const halo::FoFMembership> memberships,
    std::span<const analysis::HaloDerivedProperties> properties,
    const core::ParticleStore& particles,
    core::Real box_size,
    core::Real scale_factor,
    const std::string& physics_fingerprint,
    const RunMetadata& metadata,
    core::Real linking_length_b,
    std::uint64_t min_particles);

} // namespace hyowon::io
