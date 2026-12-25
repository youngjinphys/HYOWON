#ifdef HYOWON_HAS_MPI
#include "hyowon/ic/distributed_snapshot_ingest.hpp"

#include "hyowon/domain/mpi_global_id_check.hpp"
#include "hyowon/ic/initial_conditions.hpp"
#include "hyowon/io/snapshot_io.hpp"
#include "hyowon/math/exact_positive_sum.hpp"
#include "hyowon/runtime/mpi_collective_stage.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <mpi.h>

namespace hyowon::ic {
namespace {

// Rows rank 0 reads and routes at a time. The batch, its routed records and the
// received records are all held on top of the destination store.
constexpr std::size_t batch_particles = std::size_t{1} << 16;

void copy_rows(
    const core::ParticleStore& source,
    core::ParticleStore& destination,
    std::size_t destination_offset) {
    const std::size_t count = source.num_owned_particles();
    const auto copy = [&](auto from, auto to) {
        std::copy_n(from.begin(), count, to.begin() + destination_offset);
    };
    copy(source.get_positions_x(), destination.get_positions_x());
    copy(source.get_positions_y(), destination.get_positions_y());
    copy(source.get_positions_z(), destination.get_positions_z());
    copy(source.get_momenta_x(), destination.get_momenta_x());
    copy(source.get_momenta_y(), destination.get_momenta_y());
    copy(source.get_momenta_z(), destination.get_momenta_z());
    copy(source.get_ids(), destination.get_ids());
    if (!source.get_uniform_mass()) {
        copy(source.get_masses(), destination.get_masses());
    }
}

// A snapshot may hold its rows in any order. The domain partition requires ID
// order on every rank.
void order_rows_by_id(core::ParticleStore& particles) {
    const auto ids = particles.get_ids();
    if (std::is_sorted(ids.begin(), ids.end())) return;
    // The configuration bounds the population by the uint32 range.
    std::vector<std::uint32_t> order(ids.size());
    std::iota(order.begin(), order.end(), std::uint32_t{0});
    std::sort(order.begin(), order.end(), [ids](auto lhs, auto rhs) {
        return ids[lhs] < ids[rhs];
    });
    particles.reorder_rows(order);
}

// The number of particles that this rank will own. Rank 0 reads every position
// once for it; the second pass keeps the particles.
std::size_t count_own_particles(
    const domain::DomainDecomposition& domain_decomposition,
    core::Real box_size,
    const std::optional<InitialConditions::AdmittedSnapshot>& snapshot,
    std::size_t expected_particles,
    int rank,
    int size) {
    std::vector<std::uint64_t> owner_counts;
    runtime::run_mpi_stage(
        size, "Distributed snapshot IC owner-population census", [&] {
        if (rank != 0) return;
        owner_counts.assign(static_cast<std::size_t>(size), 0);
        for (std::size_t offset = 0; offset < expected_particles;
             offset += batch_particles) {
            const core::ParticleStore batch = io::read_snapshot_particles(
                snapshot->source.hdf5_file_id(),
                snapshot->descriptor,
                box_size,
                offset,
                std::min(batch_particles, expected_particles - offset));
            for (const core::Real position_x : batch.get_positions_x()) {
                ++owner_counts[static_cast<std::size_t>(
                    domain_decomposition.owner_rank(position_x))];
            }
        }
    });
    std::uint64_t own = 0;
    MPI_Scatter(
        owner_counts.data(), 1, MPI_UINT64_T, &own, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    return static_cast<std::size_t>(own);
}

} // namespace

void load_snapshot_distributed(
    const config::SimulationParameters& config,
    domain::DomainDecomposition& domain_decomposition,
    core::ParticleStore& particles,
    int rank,
    int size) {
    const auto expected_particles = static_cast<std::size_t>(config.num_particles());

    // Rank 0 alone opens the source.
    std::optional<InitialConditions::AdmittedSnapshot> snapshot;
    math::ExactPositiveDoubleSum observed_explicit_mass;
    runtime::run_mpi_stage(
        size, "Distributed snapshot IC exact-source admission", [&] {
        if (rank != 0) return;
        snapshot.emplace(InitialConditions::open_snapshot(config));
        if (snapshot->descriptor.unevolved_ic) config.require_permitted_lattice_start();
    });

    const std::size_t local_expected = count_own_particles(
        domain_decomposition, config.get_box().L, snapshot, expected_particles, rank, size);
    // Zero stands for a mass of each particle. Every rank keeps the kind of the
    // snapshot, also one without particles.
    core::Real uniform_mass = snapshot ? snapshot->descriptor.uniform_particle_mass : 0.0;
    MPI_Bcast(&uniform_mass, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    core::ParticleStore candidate;
    if (uniform_mass > 0.0) candidate.set_uniform_mass(uniform_mass);
    runtime::run_mpi_stage(size, "Distributed snapshot IC particle storage", [&] {
        candidate.resize(local_expected);
    });
    std::size_t candidate_write_offset = 0;

    for (std::size_t offset = 0; offset < expected_particles;
         offset += batch_particles) {
        core::ParticleStore batch;
        batch.set_uniform_mass(candidate.get_uniform_mass());
        runtime::run_mpi_stage(
            size, "Distributed snapshot IC bounded range read", [&] {
            if (rank != 0) return;
            batch = io::read_snapshot_particles(
                snapshot->source.hdf5_file_id(),
                snapshot->descriptor,
                config.get_box().L,
                offset,
                std::min(batch_particles, expected_particles - offset));
            if (!snapshot->descriptor.uniform_mass()) {
                for (const core::Real mass : batch.get_masses()) {
                    observed_explicit_mass.add(mass);
                }
            }
            order_rows_by_id(batch);
        });
        domain_decomposition.partition_domain(batch);

        runtime::run_mpi_stage(
            size, "Distributed snapshot IC routed-range accumulation", [&] {
            const std::size_t append_count = batch.num_owned_particles();
            if (append_count > local_expected - candidate_write_offset) {
                throw std::runtime_error(
                    "Distributed snapshot IC routed population exceeds the owner census");
            }
            copy_rows(batch, candidate, candidate_write_offset);
            candidate_write_offset += append_count;
        });
    }

    std::string local_verified_sha256;
    std::string local_source_run_metadata_json;
    runtime::run_mpi_stage(size, "Distributed snapshot IC completion", [&] {
        if (rank != 0) return;
        snapshot->source.verify_unchanged();
        if (!snapshot->descriptor.uniform_mass()) {
            io::require_total_mass(
                observed_explicit_mass.value(),
                config.get_cosmology().omega_m, config.get_box().L, config.get_box().N);
        }
        local_verified_sha256 = snapshot->source.sha256();
        local_source_run_metadata_json = snapshot->descriptor.run_metadata_json;
    });
    InitialConditions::publish_snapshot_provenance(
        config, local_verified_sha256, local_source_run_metadata_json, size);

    runtime::run_mpi_stage(size, "Distributed snapshot IC row ordering", [&] {
        order_rows_by_id(candidate);
    });

    domain::require_globally_unique_particle_ids(
        candidate.get_ids().first(candidate.num_owned_particles()));

    particles = std::move(candidate);
    if (rank == 0) {
        std::cout
            << "Successfully ingested " << expected_particles
            << " particles from snapshot IC file '" << config.get_ic().snapshot_file
            << "' at a = " << snapshot->descriptor.scale_factor << ".\n";
    }
}

} // namespace hyowon::ic
#endif
