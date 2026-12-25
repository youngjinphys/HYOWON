#pragma once

#include "hyowon/core/particle_store.hpp"
#include "hyowon/cosmology/drift_kick_factors.hpp"
#include "hyowon/time/time_stepper.hpp"

#include <functional>
#include <optional>

namespace hyowon {
namespace time {

class LeapfrogIntegrator {
public:
    // Adds the force at the present positions to the accelerations.
    using ForceSolverFunc = std::function<void()>;

    LeapfrogIntegrator(
        core::ParticleStore& particles,
        cosmology::DriftKickIntegrator& factors,
        ForceSolverFunc force_solver,
        core::Real box_size,
        int collective_size);

    // Returns the maximum ||D p_mid|| of the drift, infinite if a norm overflows.
    core::Real step(const TimeStep& step);

    // Refreshes the force unless the accelerations are those of this epoch.
    // Nothing else may move the particles.
    void ensure_force_at(core::Real scale_factor);

private:
    core::ParticleStore& particles_;
    cosmology::DriftKickIntegrator& factors_;
    ForceSolverFunc force_solver_;
    core::Real box_size_;
    int collective_size_;
    // Epoch of the accelerations.
    std::optional<core::Real> prepared_force_scale_factor_;

    void trigger_force_solve(core::Real scale_factor);
};

} // namespace time
} // namespace hyowon
