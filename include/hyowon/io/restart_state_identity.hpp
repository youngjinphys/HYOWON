#pragma once

#include "hyowon/core/particle_store.hpp"
#include "hyowon/time/time_stepper.hpp"

#include <string>
#include <string_view>

namespace hyowon::io {

// SHA-256 of one rank's owned particles and step clock, as a checkpoint records
// it.
std::string sha256_restart_state(
    int rank,
    int ranks,
    std::string_view dynamics_sha256,
    const time::TimeStepper& stepper,
    const core::ParticleStore& particles);

} // namespace hyowon::io
