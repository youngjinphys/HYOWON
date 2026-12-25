#pragma once

#include "hyowon/core/types.hpp"
#include "hyowon/math/periodic_box.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace hyowon::math {

// A periodic tree cube seen from one target, against the cutoff that is applied
// to the displacements of its leaves. Both answers allow for rounding: a cube
// for which neither holds must be opened.
//
// For a normal box length L and round-to-nearest with gradual underflow,
// the separately rounded centre and leaf displacements have errors of at
// most ulp(L) <= epsilon * L in component magnitude. A centre at L is
// periodically equivalent to 0. The absolute torus component distance is
// 1-Lipschitz in either endpoint. For a half-width below L/2, enlarging it
// by 4 epsilon * L covers both displacement errors and rounding of the sum.
// Wider cubes remain inconclusive for a cutoff below L/2. Near a unit squared
// norm, the extent, division, square and sum rounding errors are smaller than
// the comparison margin.
class PeriodicTreeCutoffCube {
public:
    PeriodicTreeCutoffCube(
        const core::Vec3& target,
        const core::Vec3& center,
        core::Real half,
        core::Real radius,
        core::Real box_size)
        : delta_(minimum_image_displacement(target, center, box_size)),
          half_(half + core::Real{4.0} * epsilon * box_size),
          radius_(radius) {}

    // Every leaf displacement is at least the radius away.
    bool outside() const {
        return squared_norm([this](core::Real delta) {
            return std::max(std::abs(delta) - half_, core::Real{0.0});
        }) > core::Real{1.0} + margin;
    }

    // Every leaf displacement is inside the cutoff.
    bool inside() const {
        return squared_norm([this](core::Real delta) {
            return std::abs(delta) + half_;
        }) < core::Real{1.0} - margin;
    }

private:
    static constexpr core::Real epsilon = std::numeric_limits<core::Real>::epsilon();
    static constexpr core::Real margin = 8.0 * epsilon;

    template <typename Extent>
    core::Real squared_norm(const Extent& extent) const {
        const core::Real x = extent(delta_.x) / radius_;
        const core::Real y = extent(delta_.y) / radius_;
        const core::Real z = extent(delta_.z) / radius_;
        return x * x + y * y + z * z;
    }

    core::Vec3 delta_;
    core::Real half_;
    core::Real radius_;
};

} // namespace hyowon::math
