#include "hyowon/cosmology/drift_kick_factors.hpp"

#include "hyowon/math/gauss_legendre.hpp"

#include <algorithm>
#include <cmath>

namespace hyowon {
namespace cosmology {

namespace {

core::Real factor_integral(
    const CosmologyModel& model,
    core::Real a1,
    core::Real a2,
    bool drift) {
    if (a1 == a2) return 0.0;

    // Use u=ln(a/base) so the lower endpoint is exact zero and nearby epochs
    // avoid cancellation from separately rounded absolute logarithms.
    const core::Real base = std::min(a1, a2);
    const core::Real width = std::log1p((std::max(a1, a2) - base) / base);
    const core::Real integral = math::roundoff_resolved_integral(
        [&](core::Real u) {
            const core::Real a = base * std::exp(u);
            const core::Real a_h = a * model.H(a);
            return drift ? 1.0 / (a * a_h) : 1.0 / a_h;
        },
        0.0,
        width,
        drift ? "drift factor" : "kick factor");
    return a2 > a1 ? integral : -integral;
}

} // namespace

DriftKickIntegrator::DriftKickIntegrator(const CosmologyModel& cosmo_model)
    : cosmo_model_(cosmo_model) {
}

core::Real DriftKickIntegrator::drift_factor(core::Real a1, core::Real a2) {
    return factor_integral(cosmo_model_, a1, a2, true);
}

core::Real DriftKickIntegrator::kick_factor(core::Real a1, core::Real a2) {
    return factor_integral(cosmo_model_, a1, a2, false);
}

} // namespace cosmology
} // namespace hyowon
