#include "hyowon/io/analysis_snapshot_reader.hpp"

#include "hyowon/io/snapshot_io.hpp"
#include "hyowon/math/mpi_exact_nonnegative_sum.hpp"

#include <optional>
#include <stdexcept>

namespace hyowon::io {

core::ParticleStore AnalysisSnapshot::read_particles(
    std::size_t memory_budget_bytes) const {
    // The reader allocates positions, momenta and IDs, plus masses for an
    // explicit per-particle representation. It never allocates accelerations.
    constexpr std::size_t row = 6 * sizeof(core::Real) + sizeof(core::ParticleId);
    const std::size_t bytes_per_particle =
        row + (descriptor.uniform_mass() ? 0 : sizeof(core::Real));
    if (memory_budget_bytes != 0
        && descriptor.particle_count > memory_budget_bytes / bytes_per_particle) {
        throw std::invalid_argument("Analysis snapshot particle columns exceed --analysis-memory-budget-gib");
    }

    core::ParticleStore particles = read_snapshot_particles(
        source.hdf5_file_id(), descriptor, descriptor.box_size_Mpc_h, 0,
        descriptor.particle_count);
    source.verify_unchanged();
    if (!descriptor.uniform_mass()) {
        require_total_mass(
            math::exact_nonnegative_sum(particles.size(), particles.get_masses(), std::nullopt),
            descriptor.omega_m, descriptor.box_size_Mpc_h, descriptor.particles_per_dimension);
    }
    return particles;
}

} // namespace hyowon::io
