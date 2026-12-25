#include "hyowon/analysis/halo_spin.hpp"

#include "exact_halo_moments.hpp"
#include "hyowon/cosmology/units.hpp"

namespace hyowon::analysis {

SpinResult compute_spin(
    const core::ParticleStore& particles,
    const core::Vec3& center,
    core::Real r_delta,
    core::Real mass_delta,
    core::Real box_size,
    core::Real scale_factor,
    std::span<const std::size_t> members) {
    SpinResult result;
    if (members.size() == 1) {
        result.status = "single_member_aperture";
        return result;
    }
    const auto m = moment_detail::collect_moments<false>(
        particles, center, box_size, members);

    using moment_detail::dyadic;
    using moment_detail::round_moment;
    const auto a = dyadic(scale_factor);
    const auto g = dyadic(cosmology::units::G);
    const auto mass = dyadic(mass_delta);
    const auto radius = dyadic(r_delta);

    // p=a*v_pec and r_phys=a*r_com, so a cancels in the physical J.
    const auto j_squared = m.angular_norm_square();
    const int j_exponent = 2 * (m.mass_exponent()
        + m.position_exponent() + m.momentum_exponent());

    // V² = GM/R, R = a*r_delta, hence lambda² = J²/(2*G*M³*R).
    result.status = "computed";
    result.bullock_lambda = round_moment(
        j_squared, 2 * m.weight * m.weight * g.significand
            * mass.significand * mass.significand * mass.significand
            * a.significand * radius.significand,
        j_exponent - g.exponent - 3 * mass.exponent
            - a.exponent - radius.exponent, true);
    return result;
}

} // namespace hyowon::analysis
