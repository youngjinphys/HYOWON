#pragma once

#include "hyowon/core/types.hpp"
#include "hyowon/cosmology/cosmology_model.hpp"

namespace hyowon {
namespace cosmology {

// For p=a^2 dx/dt and gravity acceleration g, KDK uses
// D=integral da/(a^3 H) and K=integral da/(a^2 H), so x+=pD and p+=gK.
// Force solvers supply g without additional scale-factor factors.
// The integrals are resolved to the rounding of binary64.
class DriftKickIntegrator {
public:
    explicit DriftKickIntegrator(const CosmologyModel& cosmo_model);

    core::Real drift_factor(core::Real a1, core::Real a2);

    core::Real kick_factor(core::Real a1, core::Real a2);

private:
    const CosmologyModel& cosmo_model_;
};

} // namespace cosmology
} // namespace hyowon
