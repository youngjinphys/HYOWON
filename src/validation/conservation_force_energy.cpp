#include "hyowon/validation/conservation_checks.hpp"

#include "hyowon/math/deterministic_sum.hpp"
#include "hyowon/math/mpi_rank_order_sum.hpp"
#include "hyowon/runtime/mpi_collective_stage.hpp"

#include <cstddef>

namespace hyowon::validation {

core::Real ConservationChecks::compute_momentum_force_contraction(
    const core::ParticleStore& particles) const {
    constexpr const char* context = "Conservation momentum-force contraction";
    core::Accum local = 0.0;
    runtime::run_mpi_stage(mpi_size_, context, [&] {
        const auto px = particles.get_momenta_x();
        const auto py = particles.get_momenta_y();
        const auto pz = particles.get_momenta_z();
        const auto gx = particles.get_accelerations_x();
        const auto gy = particles.get_accelerations_y();
        const auto gz = particles.get_accelerations_z();
        local = math::deterministic_blocked_sum(
            particles.num_owned_particles(),
            [&](std::size_t index) {
                const long double dot =
                    static_cast<long double>(px[index]) * gx[index]
                    + static_cast<long double>(py[index]) * gy[index]
                    + static_cast<long double>(pz[index]) * gz[index];
                return static_cast<core::Accum>(
                    static_cast<long double>(particles.mass_at(index)) * dot);
            });
    });
    return static_cast<core::Real>(math::mpi_rank_order_sum(local, mpi_size_, context));
}

} // namespace hyowon::validation
