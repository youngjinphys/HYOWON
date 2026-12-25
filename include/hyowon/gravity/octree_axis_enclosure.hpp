// Exact axis-enclosure relation of the octree build.
#pragma once

#include "hyowon/core/exact_binary64_norm.hpp"
#include "hyowon/core/types.hpp"

#include <cmath>
#include <limits>

namespace hyowon::gravity::detail {

struct CertifiedSum {
    core::Real sum{0.0};
    bool exact{false};
};

// Knuth's 2Sum: a + b == sum + error exactly when every operation is one
// binary64 operation rounded to nearest and none overflows. Round to nearest
// with gradual underflow is checked on every thread by configure_host_threads;
// 2Sum stays exact through gradual underflow, but not under flush-to-zero,
// which that check refuses. An overflow leaves error infinite or NaN, so
// error == 0 certifies that the rounded sum is the exact sum. With a wider
// intermediate evaluation a zero residual of the wide sum does not certify
// the narrowed one (1 + 2^-54 narrows to 1), so the certification is used
// only where FLT_EVAL_METHOD is 0.
inline CertifiedSum certified_sum(core::Real a, core::Real b) noexcept {
    const core::Real sum = a + b;
    const core::Real b_virtual = sum - a;
    const core::Real error = (a - (sum - b_virtual)) + (b - b_virtual);
    return {sum, error == 0.0};
}

// |coordinate - center| + child_half <= parent_half decided exactly by
// expanded squares: the general case of axis_extent_enclosed below, which
// takes the same inputs.
inline bool axis_extent_enclosed_accumulated(
    core::Real coordinate,
    core::Real center,
    core::Real child_half,
    core::Real parent_half) {
    if (parent_half < child_half) return false;
    if (coordinate == center) return true;
    // |c-p| <= P-H with P-H >= 0, squared and expanded so that every term is
    // a nonnegative square or product: c^2+p^2+2PH <= P^2+H^2+2cp, with the
    // cross term moved to the side where it is nonnegative.
    core::detail::ExactBinary64SquareAccumulator lhs;
    core::detail::ExactBinary64SquareAccumulator rhs;
    lhs.add_square(coordinate);
    lhs.add_square(center);
    rhs.add_square(parent_half);
    rhs.add_square(child_half);
    lhs.add_product(parent_half, child_half);
    lhs.add_product(parent_half, child_half);
    auto& cross = std::signbit(coordinate) == std::signbit(center)
        ? rhs : lhs;
    cross.add_product(coordinate, center);
    cross.add_product(coordinate, center);
    return lhs.compare(rhs) <= 0;
}

// Verify |coordinate-center|+child_half <= parent_half as an exact relation
// between finite binary64 inputs with 0 <= child_half and 0 <= parent_half.
// In a dyadic tree the difference and the extent are nearly always binary64
// values themselves; when 2Sum certifies both sums exact, the rounded extent
// decides the relation. Otherwise an outward-rounded extent settles strictly
// interior axes, and only an axis on or near the boundary needs the exact
// comparison.
inline bool axis_extent_enclosed(
    core::Real coordinate,
    core::Real center,
    core::Real child_half,
    core::Real parent_half) {
    if (parent_half < child_half) return false;
    if (coordinate == center) return true;
    if constexpr (core::binary64_evaluation) {
        const CertifiedSum difference = certified_sum(coordinate, -center);
        if (difference.exact) {
            const CertifiedSum extent = certified_sum(std::abs(difference.sum), child_half);
            if (extent.exact) return extent.sum <= parent_half;
        }
    }
    const core::Real difference_upper = std::nextafter(
        std::abs(coordinate - center),
        std::numeric_limits<core::Real>::infinity());
    const core::Real extent_upper = std::nextafter(
        difference_upper + child_half,
        std::numeric_limits<core::Real>::infinity());
    if (extent_upper <= parent_half) return true;
    return axis_extent_enclosed_accumulated(coordinate, center, child_half, parent_half);
}

} // namespace hyowon::gravity::detail
