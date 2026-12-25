#pragma once

#include "hyowon/core/types.hpp"
#include "hyowon/math/deterministic_sum.hpp"

namespace hyowon::validation {

struct ForceEnergyWorkPoint {
    core::Real scale_factor{0.0};
    core::Real hubble_rate{0.0};
    core::Real momentum_force_contraction{0.0};
    core::Real directional_potential_energy_comoving{0.0};
    core::Real directional_cic_self_energy_comoving{0.0};
    core::Real power_defect{0.0};
    core::Real power_defect_over_hubble{0.0};
};

// The work integrated so far, and the last interval. Before the first interval
// only `end` is set.
struct ForceEnergyWorkIntervalRecord {
    ForceEnergyWorkPoint start{};
    ForceEnergyWorkPoint end{};
    math::CompensatedSum integrated_work{};
    // LI residual minus the integrated work. It still contains the errors of the
    // time integration, the quadrature, the CIC-boundary convention and rounding.
    core::Real closure_residual{0.0};
};

// For fixed-comoving-kernel pure PM under p=a^2 xdot and pdot=g/a:
//   d(K+W)/dt + H(2K+W) = P_def,
//   P_def = [sum m p.g + D_p U0,raw - D_p U0,self] / a^3.
// It is not evaluated for TreePM.
ForceEnergyWorkPoint make_force_energy_work_point(
    core::Real scale_factor,
    core::Real hubble_rate,
    core::Real momentum_force_contraction,
    core::Real directional_potential_energy_comoving,
    core::Real directional_cic_self_energy_comoving);

// Add the interval from work.end to `current`: a trapezoidal integral of P_def/H
// over d ln a.
void update_force_energy_work(
    const ForceEnergyWorkPoint& current,
    core::Real delta_ln_a,
    core::Real layzer_irvine_residual,
    ForceEnergyWorkIntervalRecord& work);

} // namespace hyowon::validation
