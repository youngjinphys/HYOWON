// The TreePM short-range force term from a node's second moment of mass,
// following the monopole in an ideal expansion in the node size. The dipole
// vanishes about the exact center of mass.
//
// A source of mass m at displacement D from the target pulls with G m K(r) D.
// The second-order Taylor term of sum_a G m_a K(|D + d_a|) (D + d_a), with
// S = sum_a m_a d_a d_a^T, is
//   G [ K'/r S D + (K'/r tr S + (K'/r)'/r D.S.D) D / 2 ].
// The contribution of the isotropic part of S vanishes for the Newtonian
// force away from sources, but need not for softened or split forces.
// With K1 = r K', K2 = r^3 (K'/r)', n = D / r and
// s = S / (m l^2) for a node of mass m and side l this is
//   G m (l / r)^2 [ K1 s D + (K1 tr s + K2 n.s.n) D / 2 ].
//
// K is the softened factor minus the Gaussian long-range one, so K1 and K2 are
// too. An accepted node lies inside the cutoff. The third derivatives of every
// softened and split force are bounded, at H and H/2 of the compact kernels too,
// so with exact moments the terms left out are of third order in l at a given r.
// Rounded centers and the stored float moments add errors far below that, unless
// the node is so small that both are lost in the rounding of the positions.
#include "hyowon/gravity/force_split.hpp"

#include <cmath>
#include <numbers>

namespace hyowon::gravity {
namespace {

struct Slopes {
    core::Real k1, k2;
};

// K = 1 / (r^2 + eps^2)^(3/2); eps = 0 is the Newtonian force.
Slopes plummer(core::Real r, core::Real eps) {
    const core::Real rho2 = r * r + eps * eps;
    const core::Real x = r * r / rho2;
    const core::Real scale = 1.0 / (rho2 * std::sqrt(rho2));
    return {-3.0 * x * scale, 15.0 * x * x * scale};
}

// K = w(u) / u^3 / H^3 for u = r / H < 1, with w of softening_kernel.hpp.
Slopes compact(SofteningKernel kernel, core::Real r, core::Real eps) {
    const core::Real support =
        eps * static_cast<core::Real>(*softening_kernel_support_over_eps(kernel));
    const core::Real u = r / support;
    if (u >= 1.0) return plummer(r, 0.0);
    const core::Real scale = 1.0 / (support * support * support);
    const core::Real u2 = u * u, u3 = u2 * u;
    if (kernel == SofteningKernel::WendlandC2) {
        return {u2 * (-168.0 + u * (420.0 + u * (-360.0 + u * 105.0))) * scale,
                u3 * (420.0 + u * (-720.0 + u * 315.0)) * scale};
    }
    if (u < 0.5) return {u2 * (-76.8 + 96.0 * u) * scale, 96.0 * u3 * scale};
    return {(76.8 * u2 - 32.0 * u3 - 48.0 * u + 0.2 / u3) * scale,
            (48.0 * u - 32.0 * u3 - 1.0 / u3) * scale};
}

// K = g(q) / r_s^3 with g = (1 - M(q)) / q^3 and q = r / r_s
// (binary64_short_force.hpp). From q M' = -q^3 h, h = exp(-q^2/4) / (2 sqrt(pi)):
//   q g' = h - 3 g,  q^3 (g'/q)' = 15 g - (5 + q^2/2) h.
Slopes gaussian_long(core::Real r, core::Real split_scale) {
    const core::Real q = r / split_scale;
    const core::Real h = 0.5 * std::numbers::inv_sqrtpi_v<core::Real> * std::exp(-0.25 * q * q);
    const detail::ShortForceTableValue table = detail::short_force_table_value(q);
    const core::Real g = table.interval < detail::short_force_split_interval
        ? table.value : (1.0 - table.value) / (q * q * q);
    const core::Real scale = 1.0 / (split_scale * split_scale * split_scale);
    return {(h - 3.0 * g) * scale, (15.0 * g - (5.0 + 0.5 * q * q) * h) * scale};
}

} // namespace

core::Vec3 ForceSplitKernel::second_moment_acceleration(
    const core::Vec3& displacement,
    core::Real source_mass,
    core::Real side,
    const NodeSecondMoment& moment) const {
    const core::Vec3& d = displacement;
    const core::Real r = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
    const Slopes soft = softening_ == SofteningKernel::Plummer
        ? plummer(r, eps_) : compact(softening_, r, eps_);
    const Slopes smooth = gaussian_long(r, split_scale_);
    const core::Real k1 = soft.k1 - smooth.k1;
    const core::Real k2 = soft.k2 - smooth.k2;

    const core::Real xx = moment[0], yy = moment[1], zz = moment[2];
    const core::Real xy = moment[3], xz = moment[4], yz = moment[5];
    const core::Vec3 n = d / r;
    const core::Vec3 sn{
        xx * n.x + xy * n.y + xz * n.z,
        xy * n.x + yy * n.y + yz * n.z,
        xz * n.x + yz * n.y + zz * n.z};
    const core::Real nsn = n.x * sn.x + n.y * sn.y + n.z * sn.z;
    const core::Real size = side / r;
    return cosmology::units::G * source_mass * (size * size) * r
        * (k1 * sn + 0.5 * (k1 * (xx + yy + zz) + k2 * nsn) * n);
}

} // namespace hyowon::gravity
