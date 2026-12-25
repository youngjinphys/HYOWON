// Internal units: length Mpc/h, mass 1e10 M_sun/h, velocity km/s.
// In these units H0=100 and the h factors cancel from G.
#pragma once

#include "hyowon/core/types.hpp"

#include <cstdint>
#include <numbers>

namespace hyowon {
namespace cosmology {
namespace units {

    constexpr core::Real G_SI = 6.67430e-11; // CODATA 2018, m^3/(kg s^2)
    constexpr core::Real Mpc_in_m = 3.085677581491367e22;
    // This conventional solar mass agrees with GM_N / G(CODATA 2014) truncated
    // to six significant digits, where the IAU 2015 nominal solar mass
    // parameter is GM_N = 1.3271244e20 m^3/s^2. With G_SI (CODATA 2018),
    // G_SI*Msun_in_kg is 1.00003024 times GM_N. An internal mass m therefore
    // corresponds to m * MassUnit_in_Msun_per_h * 1.00003024 in nominal solar
    // masses per h. G cancels, up to rounding, from G*m when masses are
    // generated from the cosmological density rho_crit0, which is proportional
    // to 1/G; this does not apply to arbitrary fixed numerical masses.
    // Changing these constants requires a consistent physical unit conversion,
    // including the snapshot mass metadata.
    constexpr core::Real Msun_in_kg = 1.98847e30;

    // One internal mass unit in M_sun/h.
    constexpr core::Real MassUnit_in_Msun_per_h = 1e10;

    // SI realization of the internal base units; h factors cancel.
    constexpr core::Real MassUnit_in_kg = MassUnit_in_Msun_per_h * Msun_in_kg;
    constexpr core::Real LengthUnit_in_m = Mpc_in_m;
    constexpr core::Real VelocityUnit_in_m_s = 1000.0;

    // G in (Mpc/h)(km/s)^2/(1e10 M_sun/h).
    constexpr core::Real G = G_SI * MassUnit_in_kg / (LengthUnit_in_m * VelocityUnit_in_m_s * VelocityUnit_in_m_s);

    constexpr core::Real H0 = 100.0;

    constexpr core::Real rho_crit0 = 3.0 * H0 * H0 / (8.0 * std::numbers::pi * G);

    // The mass of each of N^3 equal particles in a box of side L.
    inline core::Real particle_mass(
        core::Real omega_m, core::Real box_size, std::uint64_t per_dimension) {
        const long double spacing = box_size / static_cast<core::Real>(per_dimension);
        return static_cast<core::Real>(
            static_cast<long double>(rho_crit0) * omega_m * spacing * spacing * spacing);
    }

    // CGS conversion constants written to snapshot metadata.
    constexpr core::Real UnitLength_in_cm = LengthUnit_in_m * 100.0;
    constexpr core::Real UnitMass_in_g = MassUnit_in_kg * 1000.0;
    constexpr core::Real UnitVelocity_in_cm_s = VelocityUnit_in_m_s * 100.0;

} // namespace units
} // namespace cosmology
} // namespace hyowon
