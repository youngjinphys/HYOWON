#include "hyowon/io/restart_checkpoint_io.hpp"
#include "hyowon/io/restart_io.hpp"

#include "hyowon/io/content_hash.hpp"
#include "hyowon/io/durable_publication.hpp"
#include "hyowon/runtime/mpi_collective_stage.hpp"
#include "hyowon/runtime/mpi_string_broadcast.hpp"

#include <charconv>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <locale>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef HYOWON_HAS_MPI
#include <mpi.h>
#endif

namespace hyowon::io {
namespace {

constexpr const char* kManifestFilename = "checkpoint.meta";
constexpr const char* kManifestHeader = "hyowon.restart.checkpoint";

struct CheckpointManifest {
    std::uint64_t step{0};
    core::Real current_a{0.0};
    core::Real delta_ln_a{0.0};
    std::vector<RestartShardRecord> shards; // one per rank
    std::string source_sha256; // of the manifest file
};

std::filesystem::path shard_path(const std::filesystem::path& directory, int rank) {
    std::string number = std::to_string(rank);
    if (number.size() < 6) number.insert(0, 6 - number.size(), '0');
    return directory / ("rank_" + number + ".hdf5");
}

std::filesystem::path checkpoint_path(
    const std::filesystem::path& restart_base,
    std::uint64_t step) {
    return restart_base.parent_path()
        / (restart_base.filename().string() + "_step_" + std::to_string(step));
}

// Commits the checkpoint: the manifest is written after every shard.
void publish_manifest(
    const std::filesystem::path& directory,
    const time::TimeStepper& stepper,
    std::span<const RestartShardRecord> shards,
    std::uint64_t configured_particle_count) {
    std::uint64_t particle_count = 0;
    for (const auto& shard : shards) particle_count += shard.particle_count;
    if (particle_count != configured_particle_count) {
        throw std::runtime_error(
            "Checkpoint global particle count does not equal configured N^3");
    }
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << kManifestHeader << '\n'
        << "ranks " << shards.size() << '\n'
        << "step " << stepper.current_step() << '\n'
        << std::setprecision(std::numeric_limits<core::Real>::max_digits10)
        << "current_a " << stepper.current_a() << '\n'
        << "delta_ln_a " << stepper.delta_ln_a() << '\n'
        << "global_particle_count " << particle_count << '\n';
    for (std::size_t rank = 0; rank < shards.size(); ++rank) {
        const auto& shard = shards[rank];
        out << "shard " << rank << ' '
            << shard.particle_count << ' '
            << shard.uniform_mass << ' '
            << std::string_view(shard.state_sha256.data(), shard.state_sha256.size())
            << '\n';
    }
    publish_text(
        directory / kManifestFilename, out.str(), "restart checkpoint manifest");
}

// Formatted extraction into unsigned integers accepts a minus sign and wraps.
bool read_count(std::istream& input, std::uint64_t& value) {
    std::string token;
    if (!(input >> token)) return false;
    const char* end = token.data() + token.size();
    const auto parsed = std::from_chars(token.data(), end, value);
    return parsed.ec == std::errc{} && parsed.ptr == end;
}

void require_token(std::istream& input, const char* expected) {
    std::string token;
    if (!(input >> token) || token != expected) {
        throw std::runtime_error(
            std::string("Checkpoint manifest expected token: ") + expected);
    }
}

CheckpointManifest read_manifest(
    const std::filesystem::path& directory,
    int ranks,
    std::uint64_t configured_particle_count) {
    if (!std::filesystem::is_directory(directory)) {
        throw std::runtime_error(
            "Restart checkpoint must be an existing directory: " + directory.string());
    }
    const auto manifest_path = directory / kManifestFilename;
    if (!std::filesystem::exists(manifest_path)) {
        throw std::runtime_error(
            "Restart checkpoint was not committed: " + manifest_path.string()
            + " is absent. The manifest is written last, so a directory "
              "without it is an interrupted checkpoint write; restart from "
              "an earlier restart_step_* directory that contains "
            + kManifestFilename + ".");
    }

    // Parse and hash the same bytes.
    const std::string bytes =
        read_regular_file(manifest_path, "Checkpoint manifest");
    std::istringstream input(bytes);
    input.imbue(std::locale::classic());

    CheckpointManifest manifest;
    manifest.source_sha256 = sha256_text(bytes);
    require_token(input, kManifestHeader);
    require_token(input, "ranks");
    int stored_ranks = 0;
    if (!(input >> stored_ranks) || stored_ranks != ranks) {
        throw std::runtime_error(
            "A restart needs the number of ranks in the line 'ranks' of "
            + manifest_path.string() + "; this run has " + std::to_string(ranks));
    }

    require_token(input, "step");
    if (!read_count(input, manifest.step)) {
        throw std::runtime_error("Checkpoint manifest step is invalid");
    }
    require_token(input, "current_a");
    if (!(input >> manifest.current_a)) {
        throw std::runtime_error("Checkpoint manifest scale factor is invalid");
    }
    require_token(input, "delta_ln_a");
    if (!(input >> manifest.delta_ln_a)) {
        throw std::runtime_error("Checkpoint manifest delta_ln_a is invalid");
    }
    require_token(input, "global_particle_count");
    std::uint64_t global_particles = 0;
    if (!read_count(input, global_particles)
        || global_particles != configured_particle_count) {
        throw std::runtime_error(
            "Checkpoint global particle count does not match configured N^3");
    }

    manifest.shards.reserve(static_cast<std::size_t>(ranks));
    std::uint64_t summed_particles = 0;
    for (int rank = 0; rank < ranks; ++rank) {
        require_token(input, "shard");
        int parsed_rank = -1;
        RestartShardRecord shard;
        std::string state_sha256;
        if (!(input >> parsed_rank) || !read_count(input, shard.particle_count)
            || !read_count(input, shard.uniform_mass) || !(input >> state_sha256)
            || parsed_rank != rank || shard.uniform_mass > 1
            || !is_canonical_sha256(state_sha256)) {
            throw std::runtime_error("Checkpoint shard manifest record is invalid");
        }
        if (shard.particle_count > configured_particle_count - summed_particles) {
            throw std::runtime_error("Checkpoint shard particle counts are invalid");
        }
        summed_particles += shard.particle_count;
        state_sha256.copy(shard.state_sha256.data(), shard.state_sha256.size());
        manifest.shards.push_back(shard);
    }
    if (summed_particles != configured_particle_count) {
        throw std::runtime_error(
            "Checkpoint shard particle counts do not reproduce global N^3");
    }

    std::string trailing;
    if (input >> trailing) {
        throw std::runtime_error(
            "Checkpoint manifest contains unexpected trailing content");
    }
    return manifest;
}

} // namespace

void write_restart_checkpoint_collective(
    const config::SimulationParameters& config,
    const core::ParticleStore& particles,
    const time::TimeStepper& stepper,
    const std::filesystem::path& restart_base,
    int rank,
    int ranks) {
    std::filesystem::path directory;
    std::vector<RestartShardRecord> shards;
    runtime::run_mpi_stage(ranks, "Create checkpoint directory", [&] {
        directory = checkpoint_path(restart_base, stepper.current_step());
        if (rank != 0) return;
        shards.resize(static_cast<std::size_t>(ranks));
        create_directory_exclusive(directory, "Checkpoint for this integration step");
    });

    RestartShardRecord local_shard;
    runtime::run_mpi_stage(ranks, "Write checkpoint rank shard", [&] {
        local_shard = write_restart_shard(
            config, particles, stepper, shard_path(directory, rank), rank, ranks);
    });

    if (ranks == 1) shards.front() = local_shard;
#ifdef HYOWON_HAS_MPI
    if (ranks > 1) {
        static_assert(std::is_trivially_copyable_v<RestartShardRecord>);
        MPI_Gather(
            &local_shard, static_cast<int>(sizeof(RestartShardRecord)), MPI_BYTE,
            shards.data(), static_cast<int>(sizeof(RestartShardRecord)), MPI_BYTE,
            0, MPI_COMM_WORLD);
    }
#endif
    runtime::run_mpi_stage(ranks, "Publish checkpoint manifest", [&] {
        if (rank == 0) {
            publish_manifest(directory, stepper, shards, config.num_particles());
        }
    });
}

std::string read_restart_checkpoint_collective(
    const config::SimulationParameters& config,
    const std::filesystem::path& checkpoint_directory,
    int rank,
    int ranks,
    core::ParticleStore& particles_out,
    time::TimeStepper& stepper_out) {
    CheckpointManifest manifest;
    runtime::run_mpi_stage(ranks, "Read checkpoint manifest", [&] {
        manifest = read_manifest(
            checkpoint_directory, ranks, config.num_particles());
    });
    runtime::require_same_text_on_all_ranks(
        manifest.source_sha256, ranks,
        "MPI ranks observed different checkpoint manifest bytes");

    runtime::run_mpi_stage(ranks, "Read checkpoint rank shard", [&] {
        particles_out = read_restart_shard(
            config, shard_path(checkpoint_directory, rank),
            manifest.shards.at(static_cast<std::size_t>(rank)),
            rank, ranks, stepper_out);
        if (stepper_out.current_step() != manifest.step
            || stepper_out.current_a() != manifest.current_a
            || stepper_out.delta_ln_a() != manifest.delta_ln_a) {
            throw std::runtime_error(
                "Decoded checkpoint shard disagrees with manifest time state");
        }
    });
    return std::move(manifest.source_sha256);
}

} // namespace hyowon::io
