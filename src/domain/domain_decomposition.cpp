#include "hyowon/domain/domain_decomposition.hpp"

#include "hyowon/domain/bounded_migration.hpp"
#include "hyowon/domain/ghost_exchange.hpp"
#include "hyowon/mesh/mpi_slab_layout.hpp"
#include "hyowon/runtime/mpi_collective_stage.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace hyowon {
namespace domain {

namespace {

#ifdef HYOWON_HAS_MPI
ExchangeParticle read_row(const core::ParticleStore& particles, std::size_t row) {
    return {
        particles.get_positions_x()[row],
        particles.get_positions_y()[row],
        particles.get_positions_z()[row],
        particles.get_momenta_x()[row],
        particles.get_momenta_y()[row],
        particles.get_momenta_z()[row],
        particles.mass_at(row),
        particles.get_ids()[row]};
}

void write_row(
    core::ParticleStore& particles, std::size_t row, const ExchangeParticle& particle) {
    particles.get_positions_x()[row] = particle.x;
    particles.get_positions_y()[row] = particle.y;
    particles.get_positions_z()[row] = particle.z;
    particles.get_momenta_x()[row] = particle.px;
    particles.get_momenta_y()[row] = particle.py;
    particles.get_momenta_z()[row] = particle.pz;
    if (!particles.get_uniform_mass()) particles.get_masses()[row] = particle.mass;
    particles.get_ids()[row] = particle.id;
}
#endif

} // namespace

DomainDecomposition::DomainDecomposition(
    const config::SimulationParameters& config,
    int rank,
    int size)
    : box_size_(config.get_box().L),
      rank_(rank),
      size_(size),
      mesh_size_(static_cast<std::size_t>(config.get_box().N_mesh)),
      mesh_cell_size_(box_size_ / static_cast<core::Real>(mesh_size_)) {
#ifdef HYOWON_HAS_FFTW_MPI
    // The distributed PM passes mesh planes between neighbouring ranks, so every
    // rank needs one. Without FFTW-MPI a rank may have none: it owns no particle.
    mesh::require_slab_on_every_rank(mesh_size_, size_);
    mesh::require_fftw_mpi_message_counts(mesh_size_, size_);
#endif
}

int DomainDecomposition::owner_rank(core::Real x) const {
    const auto plane = static_cast<std::size_t>(std::floor(x / mesh_cell_size_));
    return static_cast<int>(
        std::min(plane, mesh_size_ - 1) / mesh::mpi_slab_block(mesh_size_, size_));
}

void DomainDecomposition::partition_domain(
    core::ParticleStore& local_particles) {
    local_particles.clear_ghosts();
    if (size_ == 1) return;

#ifdef HYOWON_HAS_MPI
    const std::size_t owned = local_particles.num_owned_particles();
    const auto stays = [&](std::size_t row) {
        return owner_rank(local_particles.get_positions_x()[row]) == rank_;
    };

    std::vector<RoutedExchangeParticle> outgoing;
    runtime::run_mpi_stage(size_, "Domain migration routing", [&] {
        std::size_t leaving = 0;
        for (std::size_t row = 0; row < owned; ++row) {
            if (!stays(row)) ++leaving;
        }
        outgoing.reserve(leaving);
        for (std::size_t row = 0; row < owned; ++row) {
            if (stays(row)) continue;
            const ExchangeParticle particle = read_row(local_particles, row);
            outgoing.push_back({owner_rank(particle.x), particle});
        }
        sort_routed(outgoing);
    });

    auto incoming = exchange_migration_bounded(outgoing, size_);

    runtime::run_mpi_stage(size_, "Domain migration publication", [&] {
        std::sort(
            incoming.begin(), incoming.end(),
            [](const auto& lhs, const auto& rhs) { return lhs.id < rhs.id; });

        // Merge in place, without a second store: close the gaps of the rows
        // that left, then insert the received rows from the back.
        std::size_t kept = 0;
        for (std::size_t row = 0; row < owned; ++row) {
            if (!stays(row)) continue;
            if (row != kept) local_particles.copy_row(row, kept);
            ++kept;
        }
        std::size_t row = kept + incoming.size();
        local_particles.resize(row);
        const auto ids = local_particles.get_ids();
        while (!incoming.empty()) {
            --row;
            if (kept > 0 && ids[kept - 1] > incoming.back().id) {
                local_particles.copy_row(--kept, row);
            } else {
                write_row(local_particles, row, incoming.back());
                incoming.pop_back();
            }
        }
    });
#endif
}

void DomainDecomposition::exchange_ghosts(
    core::ParticleStore& local_particles,
    core::Real r_search) {
    domain::exchange_ghosts(
        local_particles, box_size_, mesh_size_, rank_, size_, r_search);
}

} // namespace domain
} // namespace hyowon
