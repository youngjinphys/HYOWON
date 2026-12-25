#pragma once

#include "hyowon/config/simulation_parameters.hpp"
#include "hyowon/core/particle_store.hpp"
#include "hyowon/time/time_stepper.hpp"

#include <filesystem>
#include <string>

namespace hyowon::io {

// A checkpoint is one directory per step with one shard per MPI rank and a
// manifest, which is written after all shards and holds their digests. With one
// rank the functions make no MPI call.

void write_restart_checkpoint_collective(
    const config::SimulationParameters& config,
    const core::ParticleStore& particles,
    const time::TimeStepper& stepper,
    const std::filesystem::path& restart_base,
    int rank,
    int ranks);

// Reads exactly one explicitly named checkpoint directory. Every rank verifies
// the same manifest bytes and reads only its own shard into `particles_out` and
// `stepper_out`. Returns the common manifest SHA-256 for trajectory provenance.
// After an exception the two outputs hold nothing usable.
std::string read_restart_checkpoint_collective(
    const config::SimulationParameters& config,
    const std::filesystem::path& checkpoint_directory,
    int rank,
    int ranks,
    core::ParticleStore& particles_out,
    time::TimeStepper& stepper_out);

} // namespace hyowon::io
