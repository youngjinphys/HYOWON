#pragma once

#include "hyowon/config/simulation_parameters.hpp"
#include "hyowon/core/types.hpp"
#include "hyowon/math/cubic_spline.hpp"

namespace hyowon {
namespace ic {

struct LinearPowerNormalizationDiagnostics {
    core::Real declared_sigma8_z0{0.0};
    core::Real represented_support_sigma8_z0{0.0};
    core::Real represented_support_relative_difference{0.0};
    core::Real support_k_min_h_Mpc{0.0};
    core::Real support_k_max_h_Mpc{0.0};
};

class LinearPowerSpectrum {
public:
    explicit LinearPowerSpectrum(const config::SimulationParameters& config);

    // P(k) at the configured start redshift, in (Mpc/h)^3. A wavenumber outside
    // the exact tabulated support, zero included, is rejected.
    core::Real evaluate(core::Real k) const;

    // Sigma8 of the spline over the tabulated k only, rescaled to z=0, and its
    // difference from the declared value. Neither changes the spectrum. The
    // estimate bounds no interpolation, quadrature or missing-tail error.
    const LinearPowerNormalizationDiagnostics& normalization_diagnostics() const noexcept {
        return normalization_diagnostics_;
    }

private:
    math::CubicSpline log_spline_;
    core::Real k_min_{0.0};
    core::Real k_max_{0.0};
    LinearPowerNormalizationDiagnostics normalization_diagnostics_;
};

} // namespace ic
} // namespace hyowon
