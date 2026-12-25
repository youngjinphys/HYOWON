#pragma once

#include "hyowon/config/simulation_parameters.hpp"

#include <string>

namespace hyowon {
namespace io {

// The configuration of a snapshot as `key=value` lines, stored in its
// PhysicsFingerprint attribute. Readers check the IC support, softening kernel
// and tree multipole records, and stable-ID pair links require the same text in
// both snapshots. It is not a digest of the particle state. Thread and rank
// counts, diagnostics, restart cadence and file locations are not in it.
std::string snapshot_physics_fingerprint(
    const config::SimulationParameters& config);

} // namespace io
} // namespace hyowon
