// TreePM pair forces in binary64, from polynomial tables.
//
// The tree force of one source of mass m at displacement d, |d| = r, is
//   a = G m d (f_P - f_L) = G m d F / rho^3,
// with rho^2 = r^2 + eps^2, the Plummer factor f_P = rho^-3, the Gaussian
// long-range factor f_L = (1 - M(q)) / r^3, q = r / r_s,
//   M(q) = erfc(q / 2) + q / sqrt(pi) exp(-q^2 / 4),
// and the fraction F = 1 - f_L / f_P. Two forms avoid subtracting M from 1
// at small q and losing the Gaussian tail at large q:
//   q < 2:  F = 1 - P, P = f_L / f_P = g(q) (rho / r_s)^3, g = (1 - M) / q^3;
//   q >= 2: F = M S - (S - 1), S = (rho / r)^3, and
//           S - 1 = x (2 + x + s) / (1 + s), x = (eps / r)^2, s = sqrt(1 + x).
//
// The compact kernels (softening_kernel.hpp) replace f_P by w(u) / r^3,
// u = r / H, with w = 1 from the support H on:
//   r < H:   a = G m d (A - B) / H^3,  A = w(u) / u^3, B = g(q) (H / r_s)^3;
//   r >= H:  a = G m d F / r^3,  F = 1 - g(q) q^3 for q < 2, else M(q).
// A is a sum of positive terms (for the spline from u = 1/2 on, divided by u^3),
// and g(q) is (1 - M) / q^3 for q >= 2.
//
// g and M are piecewise polynomials (short_force_tables.inc, written by
// tools/generate_short_force_tables.py) in the exact local variable s = 16 q - o_j,
// with a relative error below 1.86 u for g and 3.12 u for M, u = 2^-53, which
// tools/verify_short_force_tables.py checks with Arb. They end at q = 12, where M
// has fallen to 1.6e-15; beyond, M is taken as zero.
//
// A force is good to some ten rounding errors of the two forces whose difference it
// is (tests/short_range_force.cpp), so where they nearly cancel, its sign can be
// wrong. Every operation is a basic one or a square root: where double expressions
// are evaluated in binary64 and not contracted into fused multiply-adds, which the
// build turns off, the result depends neither on the libm nor on the platform.
#pragma once

#include "hyowon/core/types.hpp"
#include "hyowon/cosmology/units.hpp"
#include "hyowon/gravity/softening_kernel.hpp"

#include <cmath>

namespace hyowon::gravity::detail {

#include "hyowon/gravity/short_force_tables.inc"

struct ShortForceTableValue {
    core::Real value{0.0};
    int interval{0};
};

// g(q) for 0 <= q < 2 and M(q) from 2 on.
inline ShortForceTableValue short_force_table_value(core::Real q) noexcept {
    const core::Real sixteen_q = q * short_force_intervals_per_unit;
    if (!(sixteen_q < short_force_interval_count)) return {0.0, short_force_interval_count};
    const int interval = static_cast<int>(sixteen_q);
    // 16 q - o_j is exact: o_0 = 0, and for j >= 1 both terms lie in [j, j + 1).
    const core::Real offset = interval == 0 ? 0.0 : interval + 0.5;
    const core::Real s = sixteen_q - offset;
    const double* c = short_force_coefficients[interval];
    core::Real value = c[short_force_degree];
    for (int k = short_force_degree - 1; k >= 0; --k) {
        value = value * s + c[k];
    }
    return {value, interval};
}

// Adding +0 turns a zero of either sign into +0 and leaves the rest.
inline core::Vec3 along_displacement(core::Real coefficient, const core::Vec3& d) noexcept {
    return {coefficient * d.x + 0.0, coefficient * d.y + 0.0, coefficient * d.z + 0.0};
}

inline core::Vec3 plummer_short_range_acceleration(
    const core::Vec3& d,
    core::Real source_mass,
    core::Real eps,
    core::Real split_scale) noexcept {
    const core::Real r2 = (d.x * d.x + d.y * d.y) + d.z * d.z;
    const ShortForceTableValue table = short_force_table_value(std::sqrt(r2) / split_scale);
    const core::Real eps2 = eps * eps;
    const core::Real rho2 = r2 + eps2;
    const core::Real rho = std::sqrt(rho2);
    core::Real fraction = 0.0;
    if (table.interval < short_force_split_interval) {
        const core::Real w = rho / split_scale;
        fraction = 1.0 - table.value * ((w * w) * w);
    } else {
        const core::Real x = eps2 / r2;
        const core::Real s = std::sqrt(1.0 + x);
        const core::Real s_minus_one = (x * ((2.0 + x) + s)) / (1.0 + s);
        fraction = table.value * (1.0 + s_minus_one) - s_minus_one;
    }
    return along_displacement(
        ((cosmology::units::G * source_mass) * fraction) * (1.0 / (rho2 * rho)), d);
}

// The same for a compact softening kernel (force_split.cpp).
core::Vec3 compact_short_range_acceleration(
    SofteningKernel softening,
    const core::Vec3& d,
    core::Real source_mass,
    core::Real eps,
    core::Real split_scale) noexcept;

} // namespace hyowon::gravity::detail
