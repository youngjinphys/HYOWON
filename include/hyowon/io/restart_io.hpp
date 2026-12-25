#pragma once

#include "hyowon/core/particle_store.hpp"
#include "hyowon/time/time_stepper.hpp"
#include "hyowon/config/simulation_parameters.hpp"
#include "hyowon/io/content_hash.hpp"

#include <array>
#include <cstdint>
#include <filesystem>

namespace hyowon {
namespace io {

// Checkpoints contain particle and exact step state, input/dynamics identity,
// and a persisted-state digest. Numbers are stored little-endian; the digest is
// computed only on a little-endian host.

// The checkpoint manifest entry of one shard. MPI ranks exchange it as bytes.
struct RestartShardRecord {
    std::uint64_t particle_count{0};
    std::uint64_t uniform_mass{0}; // 0 or 1
    std::array<char, SHA256_HEX_CHARACTER_COUNT> state_sha256{};
};

// Codec for one shard. The checkpoint functions add the manifest that commits
// the shards of all ranks.
RestartShardRecord write_restart_shard(
    const config::SimulationParameters& config,
    const core::ParticleStore& particles,
    const time::TimeStepper& stepper,
    const std::filesystem::path& path,
    int rank,
    int ranks);

// Returns the particles of one shard and sets `stepper`, which supplies the
// configured step boundaries, to its step. After an exception `stepper` holds
// nothing usable: the caller must end the run.
core::ParticleStore read_restart_shard(
    const config::SimulationParameters& config,
    const std::filesystem::path& path,
    const RestartShardRecord& expected,
    int rank,
    int ranks,
    time::TimeStepper& stepper);

} // namespace io
} // namespace hyowon
