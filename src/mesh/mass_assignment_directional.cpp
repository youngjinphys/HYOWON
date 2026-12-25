#include "hyowon/mesh/mass_assignment.hpp"

#include "cic_coordinate.hpp"
#include "hyowon/math/deterministic_sum.hpp"

namespace hyowon::mesh {

core::Accum CICMassAssignment::interpolate_mass_weighted_directional_derivative(
    const RealField& field,
    const RealField* right_ghost,
    std::span<const core::Real> pos_x,
    std::span<const core::Real> pos_y,
    std::span<const core::Real> pos_z,
    std::span<const core::Real> masses,
    std::optional<core::Real> uniform_mass,
    std::span<const core::Real> direction_x,
    std::span<const core::Real> direction_y,
    std::span<const core::Real> direction_z) const {
    const detail::CICCoordinateAxis axis(geom_);
    const long double inverse_dx = 1.0L / static_cast<long double>(geom_.cell_size());
    return math::deterministic_blocked_sum(
        pos_x.size(),
        [&](std::size_t particle) -> core::Accum {
            const auto [weight, value] = detail::gather_cic_stencil(
                geom_, axis, field, right_ghost,
                pos_x[particle], pos_y[particle], pos_z[particle]);
            long double gradient_x = 0.0L;
            long double gradient_y = 0.0L;
            long double gradient_z = 0.0L;
            for (int a = 0; a < 2; ++a) {
                for (int b = 0; b < 2; ++b) {
                    gradient_x +=
                        (static_cast<long double>(value[1][a][b]) - value[0][a][b])
                        * weight[1][a] * weight[2][b];
                    gradient_y +=
                        (static_cast<long double>(value[a][1][b]) - value[a][0][b])
                        * weight[0][a] * weight[2][b];
                    gradient_z +=
                        (static_cast<long double>(value[a][b][1]) - value[a][b][0])
                        * weight[0][a] * weight[1][b];
                }
            }
            const long double directional =
                direction_x[particle] * (gradient_x * inverse_dx)
                + direction_y[particle] * (gradient_y * inverse_dx)
                + direction_z[particle] * (gradient_z * inverse_dx);
            const core::Real mass =
                uniform_mass ? *uniform_mass : masses[particle];
            return static_cast<core::Accum>(mass * directional);
        });
}

} // namespace hyowon::mesh
