#include "hyowon/analysis/halo_vmax.hpp"

#include "hyowon/core/exact_binary64_norm.hpp"
#include "hyowon/cosmology/units.hpp"
#include "hyowon/halo/periodic_neighbor_index.hpp"
#include "hyowon/math/exact_positive_sum.hpp"

#include <cmath>
#include <cstddef>
#include <vector>

namespace hyowon::analysis {
namespace {

core::Real distance(const core::detail::ExactBinary64PositiveDyadic& squared) {
    const int odd = squared.exponent & 1;
    return std::scalbn(
        std::sqrt(std::scalbn(squared.mantissa, odd)), (squared.exponent - odd) / 2);
}

} // namespace

VmaxResult compute_vmax(
    const core::ParticleStore& particles,
    const core::Vec3& center,
    core::Real box_size,
    std::span<const std::size_t> member_indices,
    core::Real scale_factor) {
    const halo::RadialOrder order(center, box_size);
    std::vector<halo::RadialMember> members;
    order.sort(particles, member_indices, members);

    math::ExactPositiveDoubleSum enclosed_mass_accumulator;
    long double best_v_squared = 0.0L;
    core::Real best_radius = 0.0;

    std::size_t shell_begin = 0;
    while (shell_begin < members.size()) {
        std::size_t shell_end = shell_begin + 1;
        while (shell_end < members.size()
               && order.compare(members[shell_begin], members[shell_end]) == 0) {
            ++shell_end;
        }
        for (std::size_t index = shell_begin; index < shell_end; ++index) {
            enclosed_mass_accumulator.add(
                particles.mass_at(members[index].particle_index));
        }

        const core::Real shell_radius = distance(members[shell_begin].squared_distance_key);
        if (shell_radius == 0.0) {
            shell_begin = shell_end;
            continue;
        }

        // M(<r) of a closed sphere includes its whole shell, so Vc is evaluated
        // after all equidistant members have been added.
        const long double v_squared =
            static_cast<long double>(cosmology::units::G)
            * enclosed_mass_accumulator.value()
            / (static_cast<long double>(scale_factor) * shell_radius);
        if (v_squared > best_v_squared) {
            best_v_squared = v_squared;
            best_radius = shell_radius;
        }
        shell_begin = shell_end;
    }
    // Zero if every member lies on the center.
    if (best_v_squared == 0.0L) return {};
    return {true, static_cast<core::Real>(std::sqrt(best_v_squared)), best_radius};
}

} // namespace hyowon::analysis
