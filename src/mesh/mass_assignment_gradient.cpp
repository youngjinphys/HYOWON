#include "hyowon/mesh/mass_assignment.hpp"

#include "cic_coordinate.hpp"
#include "hyowon/runtime/thread_policy.hpp"

#include <array>
#include <cstdint>

namespace hyowon {
namespace mesh {

void CICMassAssignment::interpolate_centered_gradient3_add(
    const RealField& potential,
    const PotentialHalo& halo,
    std::span<const core::Real> pos_x,
    std::span<const core::Real> pos_y,
    std::span<const core::Real> pos_z,
    std::span<core::Real> out_x,
    std::span<core::Real> out_y,
    std::span<core::Real> out_z) const {
    const std::size_t n = geom_.grid_size();
    const auto wrap = [&](std::size_t index, int offset) {
        return geom_.wrap_index(static_cast<std::int64_t>(index) + offset);
    };
    const std::size_t begin = geom_.local_0_start();
    const std::size_t end = begin + geom_.local_n0();
    const std::size_t left = wrap(begin, -1);
    const std::size_t right = wrap(end, 0);
    const auto plane_data = [&](std::size_t gx) {
        if (gx >= begin && gx < end) {
            return potential.data() + geom_.real_index(gx - begin, 0, 0);
        }
        if (gx == left) return halo.left->data();
        return (gx == right ? halo.right : halo.second_right)->data();
    };

    const detail::CICCoordinateAxis axis(geom_);
    const core::Real two_dx = 2.0 * geom_.cell_size();
#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel for schedule(static) \
        if(runtime::should_use_host_parallel_team(pos_x.size()))
#endif
    for (std::size_t particle = 0; particle < pos_x.size(); ++particle) {
        const auto x = axis(pos_x[particle]);
        const auto y = axis(pos_y[particle]);
        const auto z = axis(pos_z[particle]);
        const auto wx = detail::cic_gather_axis_weights(x.fraction);
        const auto wy = detail::cic_gather_axis_weights(y.fraction);
        const auto wz = detail::cic_gather_axis_weights(z.fraction);
        std::array<core::Real, 3> gathered{};
        for (int ox = 0; ox < 2; ++ox) {
            const std::size_t gx = geom_.wrap_index(x.base + ox);
            const core::Real* plane = plane_data(gx);
            const core::Real* x_plus = plane_data(wrap(gx, 1));
            const core::Real* x_minus = plane_data(wrap(gx, -1));
            for (int oy = 0; oy < 2; ++oy) {
                const std::size_t gy = geom_.wrap_index(y.base + oy);
                const std::size_t row = gy * n;
                const std::size_t row_plus = wrap(gy, 1) * n;
                const std::size_t row_minus = wrap(gy, -1) * n;
                for (int oz = 0; oz < 2; ++oz) {
                    const std::size_t gz = geom_.wrap_index(z.base + oz);
                    const core::Real weight = wx[ox] * wy[oy] * wz[oz];
                    const core::Real difference_x =
                        x_plus[row + gz] - x_minus[row + gz];
                    const core::Real difference_y =
                        plane[row_plus + gz] - plane[row_minus + gz];
                    const core::Real difference_z =
                        plane[row + wrap(gz, 1)] - plane[row + wrap(gz, -1)];
                    gathered[0] += weight * (-difference_x / two_dx);
                    gathered[1] += weight * (-difference_y / two_dx);
                    gathered[2] += weight * (-difference_z / two_dx);
                }
            }
        }
        out_x[particle] += gathered[0];
        out_y[particle] += gathered[1];
        out_z[particle] += gathered[2];
    }
}

} // namespace mesh
} // namespace hyowon
