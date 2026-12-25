#include "hyowon/time/leapfrog_integrator.hpp"
#include "hyowon/math/periodic_box.hpp"
#include "hyowon/runtime/thread_policy.hpp"
#include "hyowon/runtime/mpi_collective_stage.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <utility>

namespace hyowon {
namespace time {
LeapfrogIntegrator::LeapfrogIntegrator(
    core::ParticleStore& particles,
    cosmology::DriftKickIntegrator& factors,
    ForceSolverFunc force_solver,
    core::Real box_size,
    int collective_size)
    : particles_(particles),
      factors_(factors),
      force_solver_(std::move(force_solver)),
      box_size_(box_size),
      collective_size_(collective_size) {
}

void LeapfrogIntegrator::trigger_force_solve(core::Real scale_factor) {
    // A failed refresh cannot leave the previous epoch marked valid.
    prepared_force_scale_factor_.reset();
    std::span<core::Real> acc_x, acc_y, acc_z;
    runtime::run_mpi_stage(collective_size_, "Leapfrog force preparation", [&] {
        // Allocate omitted storage before any rank enters callback collectives.
        acc_x = particles_.get_accelerations_x();
        acc_y = particles_.get_accelerations_y();
        acc_z = particles_.get_accelerations_z();
    });

#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel for schedule(static) \
        if(runtime::should_use_host_parallel_team(acc_x.size()))
#endif
    for (std::size_t i = 0; i < acc_x.size(); ++i) {
        acc_x[i] = 0.0;
        acc_y[i] = 0.0;
        acc_z[i] = 0.0;
    }

    // Callbacks that perform collectives must synchronize their own internal
    // stages.
    runtime::run_mpi_stage(collective_size_, "Leapfrog force callback", [&] {
        force_solver_();
    });

    prepared_force_scale_factor_ = scale_factor;
}

void LeapfrogIntegrator::ensure_force_at(core::Real scale_factor) {
    if (prepared_force_scale_factor_ != scale_factor) trigger_force_solve(scale_factor);
}

core::Real LeapfrogIntegrator::step(const TimeStep& step) {
    ensure_force_at(step.a_begin());

    core::Real D = 0.0, K1 = 0.0, K2 = 0.0;
    runtime::run_mpi_stage(collective_size_, "Leapfrog drift/kick factors", [&] {
        D = factors_.drift_factor(step.a_begin(), step.a_end());
        K1 = factors_.kick_factor(step.a_begin(), step.a_half());
        K2 = factors_.kick_factor(step.a_half(), step.a_end());
    });

    using Components = std::array<std::span<core::Real>, 3>;
    const Components position{
        particles_.get_positions_x(),
        particles_.get_positions_y(),
        particles_.get_positions_z()};
    Components momentum, acceleration;
    const auto fetch_kick_fields = [&] {
        momentum = {
            particles_.get_momenta_x(),
            particles_.get_momenta_y(),
            particles_.get_momenta_z()};
        acceleration = {
            particles_.get_accelerations_x(),
            particles_.get_accelerations_y(),
            particles_.get_accelerations_z()};
    };
    fetch_kick_fields();

    // The cached force belongs to the positions before this drift. The kicks and
    // the drift refuse a state that is not finite, and with it a force that is not:
    // no other code checks one. A failed update leaves particles partly advanced;
    // the run ends.
    prepared_force_scale_factor_.reset();
    core::Real maximum_drift = 0.0;
    int invalid = 0;
    std::size_t N = particles_.num_owned_particles();
#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel for reduction(max:maximum_drift) \
        reduction(|:invalid) schedule(static) \
        if(runtime::should_use_host_parallel_team(N))
#endif
    for (std::size_t i = 0; i < N; ++i) {
        core::Real drift[3];
        for (std::size_t axis = 0; axis < 3; ++axis) {
            core::Real& p = momentum[axis][i];
            core::Real& x = position[axis][i];
            p += acceleration[axis][i] * K1;
            drift[axis] = p * D;
            // Whole-box translations carry no information on the torus. Without
            // them the sum is O(L) and keeps the sub-box coordinate.
            x = math::wrap(
                math::wrap(x, box_size_) + math::minimum_image(drift[axis], box_size_),
                box_size_);
            invalid |= !std::isfinite(p) || !std::isfinite(x);
        }
        maximum_drift = std::max(
            maximum_drift, core::scale_safe_norm3(drift[0], drift[1], drift[2]));
    }
    runtime::synchronize_mpi_failure(invalid, collective_size_,
        "The first kick and the drift gave a momentum or a position that is not finite");

    trigger_force_solve(step.a_end());

    // The force callback may migrate particles and reallocate storage.
    N = particles_.num_owned_particles();
    fetch_kick_fields();
#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel for reduction(|:invalid) schedule(static) \
        if(runtime::should_use_host_parallel_team(N))
#endif
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t axis = 0; axis < 3; ++axis) {
            momentum[axis][i] += acceleration[axis][i] * K2;
            invalid |= !std::isfinite(momentum[axis][i]);
        }
    }
    runtime::synchronize_mpi_failure(invalid, collective_size_,
        "The second kick gave a momentum that is not finite");
    return maximum_drift;
}

} // namespace time
} // namespace hyowon
