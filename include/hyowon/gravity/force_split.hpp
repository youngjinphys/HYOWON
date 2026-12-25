// Gaussian TreePM split:
//   phi_L(k) = phi_N(k) exp(-k^2 r_s^2),
//   M(q) = erfc(q/2) + q/sqrt(pi) exp(-q^2/4), q = r/r_s,
// where M is the part of the Newtonian pair force that the mesh leaves out. For a
// softened force the tree adds f_softened - f_Newtonian,long, not f_softened M.
// The matching potential correction is shifted to zero at r_cut; the potential is
// continuous there, while the force is generally discontinuous.
#pragma once

#include "hyowon/core/types.hpp"
#include "hyowon/gravity/binary64_short_force.hpp"
#include "hyowon/gravity/softening_kernel.hpp"
#include "hyowon/gravity/tree_multipole.hpp"

namespace hyowon {
namespace gravity {

class ForceSplitKernel {
public:
    // Takes the configured cutoff radius itself. Rebuilding it from a
    // multiplier (r_cut / r_s) * r_s can move it by one ulp, so the pair
    // test would disagree with the ghost width and the energy diagnostic.
    ForceSplitKernel(
        core::Real split_scale,
        core::Real cutoff_radius,
        core::Real eps,
        SofteningKernel softening = SofteningKernel::Plummer);

    core::Real cutoff_radius() const noexcept { return cutoff_radius_; }

    // The tree acceleration G m d (f_softened - f_long) toward a source of mass m
    // at displacement d (binary64_short_force.hpp). The cutoff is the caller's.
    core::Vec3 short_range_acceleration(
        const core::Vec3& displacement,
        core::Real source_mass) const noexcept {
        return softening_ == SofteningKernel::Plummer
            ? detail::plummer_short_range_acceleration(
                displacement, source_mass, eps_, split_scale_)
            : detail::compact_short_range_acceleration(
                softening_, displacement, source_mass, eps_, split_scale_);
    }

    // The force of a tree node's second moment of mass, which adds to that of
    // its mass at its center of mass, displacement away. side is the unit of
    // length of the moment (force_split_second_moment.cpp).
    core::Vec3 second_moment_acceleration(
        const core::Vec3& displacement,
        core::Real source_mass,
        core::Real side,
        const NodeSecondMoment& moment) const;

    // Q(r) - Q(r_cut) for r < r_cut and zero otherwise, where Q is the softened
    // potential less the Gaussian long-range one, both per -G m: 1/hypot(r, eps)
    // for Plummer, -W(r/H)/H inside the support H of a compact kernel and 1/r
    // outside it, less erf(r/(2 r_s))/r. Multiply by -G m_i m_j/a for the
    // peculiar potential energy of a pair.
    // The shift applies only to pairs inside r_cut, so with softening and the
    // finite mesh the energy differs from the periodic Ewald energy by more than
    // a constant.
    core::Real short_range_potential_correction(core::Real r) const;

private:
    long double potential(long double r) const;

    core::Real split_scale_;
    core::Real cutoff_radius_;
    core::Real eps_;
    SofteningKernel softening_;
    long double cutoff_potential_;
};

} // namespace gravity
} // namespace hyowon
