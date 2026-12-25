#include "hyowon/gravity/force_split.hpp"

#include <cmath>
#include <numbers>

namespace hyowon::gravity {
namespace {

// W(u) of a compact kernel for u = r/H < 1 (softening_kernel.hpp).
long double compact_potential(SofteningKernel kernel, long double u) {
    const long double u2 = u * u;
    if (kernel == SofteningKernel::WendlandC2) {
        return -3 + u2 * (7 + u2 * (-21 + u * (28 + u * (-15 + 3 * u))));
    }
    if (u < 0.5L) {
        return -14.0L / 5 + u2 * (16.0L / 3 + u2 * (-48.0L / 5 + 32.0L / 5 * u));
    }
    return -16.0L / 5 + 1 / (15 * u)
        + u2 * (32.0L / 3 + u * (-16 + u * (48.0L / 5 - 32.0L / 15 * u)));
}

// w(u)/u^3 of the Wendland C2 kernel, 0 <= u <= 1: the Bernstein form
// 14 v^5 + 70 u v^4 + 56 u^2 v^3 + 28 u^3 v^2 + 8 u^4 v + u^5, v = 1 - u.
core::Real wendland_c2_mass_over_cube(core::Real u) noexcept {
    const core::Real v = 1.0 - u;
    const core::Real u2 = u * u;
    const core::Real u3 = u2 * u;
    return ((((14.0 * v + 70.0 * u) * v + 56.0 * u2) * v + 28.0 * u3) * v
            + 8.0 * (u2 * u2)) * v + u3 * u2;
}

// w(u)/u^3 of the cubic spline, 0 <= u <= 1, in Bernstein form on each piece.
core::Real cubic_spline_mass_over_cube(core::Real u) noexcept {
    if (u < 0.5) {
        const core::Real t = 2.0 * u;
        const core::Real v = 1.0 - t;
        return (((32.0 / 3.0) * v + 32.0 * t) * v + 22.4 * (t * t)) * v
            + (76.0 / 15.0) * ((t * t) * t);
    }
    // Both exact.
    const core::Real s = 2.0 * u - 1.0;
    const core::Real v = 2.0 * (1.0 - u);
    const core::Real s2 = s * s;
    const core::Real s3 = s2 * s;
    const core::Real mass = (((((19.0 / 30.0) * v + 4.8 * s) * v + 14.0 * s2) * v
                                + 20.0 * s3) * v + 15.0 * (s2 * s2)) * v;
    return ((mass + 6.0 * (s3 * s2)) * v + s3 * s3) / ((u * u) * u);
}

} // namespace

core::Vec3 detail::compact_short_range_acceleration(
    SofteningKernel softening,
    const core::Vec3& d,
    core::Real source_mass,
    core::Real eps,
    core::Real split_scale) noexcept {
    const core::Real r2 = (d.x * d.x + d.y * d.y) + d.z * d.z;
    const core::Real r = std::sqrt(r2);
    const core::Real q = r / split_scale;
    const ShortForceTableValue table = short_force_table_value(q);
    const bool small_q = table.interval < short_force_split_interval;
    const core::Real support = eps * static_cast<core::Real>(
        *softening_kernel_support_over_eps(softening));
    core::Real factor = 0.0;
    if (r < support) {
        const core::Real u = r / support;
        const core::Real softened = softening == SofteningKernel::WendlandC2
            ? wendland_c2_mass_over_cube(u) : cubic_spline_mass_over_cube(u);
        const core::Real g = small_q ? table.value : (1.0 - table.value) / ((q * q) * q);
        const core::Real h = support / split_scale;
        factor = (softened - g * ((h * h) * h)) * (1.0 / ((support * support) * support));
    } else {
        const core::Real fraction = small_q ? 1.0 - table.value * ((q * q) * q) : table.value;
        factor = fraction * (1.0 / (r2 * r));
    }
    return along_displacement((cosmology::units::G * source_mass) * factor, d);
}

ForceSplitKernel::ForceSplitKernel(
    core::Real split_scale,
    core::Real cutoff_radius,
    core::Real eps,
    SofteningKernel softening)
    : split_scale_(split_scale),
      cutoff_radius_(cutoff_radius),
      eps_(eps),
      softening_(softening),
      cutoff_potential_(potential(cutoff_radius)) {}

long double ForceSplitKernel::potential(long double r) const {
    const long double long_range = r == 0
        ? std::numbers::inv_sqrtpi_v<long double> / split_scale_
        : std::erf(r / (2 * static_cast<long double>(split_scale_))) / r;
    if (softening_ == SofteningKernel::Plummer) {
        return 1 / std::hypot(r, static_cast<long double>(eps_)) - long_range;
    }
    const long double support = *softening_kernel_support_over_eps(softening_) * eps_;
    return (r < support ? -compact_potential(softening_, r / support) / support : 1 / r)
        - long_range;
}

core::Real ForceSplitKernel::short_range_potential_correction(core::Real r) const {
    return r < cutoff_radius_
        ? static_cast<core::Real>(potential(r) - cutoff_potential_) : 0.0;
}

} // namespace hyowon::gravity
