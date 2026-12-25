#include "hyowon/validation/force_energy_work.hpp"

namespace hyowon::validation {

ForceEnergyWorkPoint make_force_energy_work_point(
    core::Real scale_factor,
    core::Real hubble_rate,
    core::Real momentum_force_contraction,
    core::Real directional_potential_energy_comoving,
    core::Real directional_cic_self_energy_comoving) {
    const long double a = scale_factor;
    const long double power =
        (static_cast<long double>(momentum_force_contraction)
         + directional_potential_energy_comoving
         - directional_cic_self_energy_comoving) / (a * a * a);
    return {
        scale_factor,
        hubble_rate,
        momentum_force_contraction,
        directional_potential_energy_comoving,
        directional_cic_self_energy_comoving,
        static_cast<core::Real>(power),
        static_cast<core::Real>(power / hubble_rate)};
}

void update_force_energy_work(
    const ForceEnergyWorkPoint& current,
    core::Real delta_ln_a,
    core::Real layzer_irvine_residual,
    ForceEnergyWorkIntervalRecord& work) {
    work.start = work.end;
    work.end = current;
    work.integrated_work.add(0.5L * delta_ln_a
        * (static_cast<long double>(work.start.power_defect_over_hubble)
           + current.power_defect_over_hubble));
    work.closure_residual = static_cast<core::Real>(
        layzer_irvine_residual - work.integrated_work.value());
}

} // namespace hyowon::validation
