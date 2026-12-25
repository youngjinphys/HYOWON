// Geometry of the periodic box shared by force, halo, domain and analysis code.
//
// Every position is in [0, L)^3, as core::ParticleStore holds it; wrap() puts it
// there. Whether two positions are closer directly or across the boundary, and how
// their distance compares with a radius or another distance, is decided exactly
// from the represented coordinates. A displacement is that shorter way, rounded.
#pragma once

#include "hyowon/core/exact_binary64_norm.hpp"
#include "hyowon/core/types.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace hyowon {
namespace math {

// x modulo L in [0, L).
inline core::Real wrap(core::Real x, core::Real L) {
    if (x >= 0.0 && x < L) return x;
    core::Real wrapped = std::fmod(x, L);
    if (wrapped < 0.0) wrapped += L;
    // The sum can round to L.
    if (wrapped >= L) wrapped = 0.0;
    return wrapped + 0.0; // no negative zero
}

// dx modulo L in [-L/2, L/2).
inline core::Real minimum_image(core::Real dx, core::Real L) {
    const core::Real half_L = 0.5 * L;
    if (dx >= -half_L && dx < half_L) return dx;
    core::Real wrapped = std::remainder(dx, L);
    if (wrapped >= half_L) wrapped -= L;
    return wrapped + 0.0;
}

// The shorter way between two coordinates; on the cut locus, half a box apart, both
// are equally long.
enum class MinimumImageRoute {
    Direct,
    AcrossBoundary,
    CutLocus,
};

// high - L/2 is exact for high >= L/2 (Sterbenz), and with it the comparisons.
inline MinimumImageRoute minimum_image_route(
    core::Real from, core::Real to, core::Real L) {
    const core::Real high = std::max(from, to);
    const core::Real low = std::min(from, to);
    const core::Real half_L = 0.5 * L;
    if (high < half_L) return MinimumImageRoute::Direct;
    const core::Real threshold = high - half_L;
    if (low > threshold) return MinimumImageRoute::Direct;
    if (low < threshold) return MinimumImageRoute::AcrossBoundary;
    return MinimumImageRoute::CutLocus;
}

// to - from the shorter way, rounded once or twice, so that it can be +-L/2 even
// where that way is unique. The cut locus gives -L/2.
inline core::Real minimum_image_displacement(
    core::Real from, core::Real to, core::Real L) {
    const auto route = minimum_image_route(from, to, L);
    const core::Real high = std::max(from, to);
    const core::Real low = std::min(from, to);
    const core::Real magnitude = route == MinimumImageRoute::AcrossBoundary
        ? (L - high) + low
        : high - low;
    if (magnitude == 0.0) return 0.0;
    const bool positive = route != MinimumImageRoute::CutLocus
        && (to >= from) == (route == MinimumImageRoute::Direct);
    return positive ? magnitude : -magnitude;
}

inline core::Vec3 minimum_image_displacement(
    const core::Vec3& from, const core::Vec3& to, core::Real L) {
    return {
        minimum_image_displacement(from.x, to.x, L),
        minimum_image_displacement(from.y, to.y, L),
        minimum_image_displacement(from.z, to.z, L)};
}

// Whether the shorter way is unique on every axis.
inline bool minimum_image_displacement_is_directionally_unique(
    const core::Vec3& from, const core::Vec3& to, core::Real L) {
    return minimum_image_route(from.x, to.x, L) != MinimumImageRoute::CutLocus
        && minimum_image_route(from.y, to.y, L) != MinimumImageRoute::CutLocus
        && minimum_image_route(from.z, to.z, L) != MinimumImageRoute::CutLocus;
}

// The rounded distance along one axis.
inline core::Real minimum_image_distance(
    core::Real from, core::Real to, core::Real L) {
    const core::Real high = std::max(from, to);
    const core::Real low = std::min(from, to);
    return std::min(high - low, (L - high) + low);
}

namespace detail {

// An exact squared distance as the difference of two sums of products.
struct ExactSquaredDistance {
    core::detail::ExactBinary64SquareAccumulator positive;
    core::detail::ExactBinary64SquareAccumulator negative;

    ExactSquaredDistance(const core::Vec3& from, const core::Vec3& to, core::Real L) {
        add_axis(from.x, to.x, L);
        add_axis(from.y, to.y, L);
        add_axis(from.z, to.z, L);
    }

    void add_axis(core::Real from, core::Real to, core::Real L) {
        if (from == to) return;
        const core::Real high = std::max(from, to);
        const core::Real low = std::min(from, to);
        // (high - low)^2 = high^2 + low^2 - 2 high low
        positive.add_square(high);
        positive.add_square(low);
        negative.add_product(high, low);
        negative.add_product(high, low);
        if (minimum_image_route(from, to, L) != MinimumImageRoute::AcrossBoundary) return;
        // (L - high + low)^2 = (high - low)^2 + L^2 + 2 L low - 2 L high
        positive.add_square(L);
        positive.add_product(L, low);
        positive.add_product(L, low);
        negative.add_product(L, high);
        negative.add_product(L, high);
    }
};

} // namespace detail

// -1, 0 or +1 as the exact distance is below, equal to or above the radius.
inline int minimum_image_distance_to_radius_compare(
    const core::Vec3& from, const core::Vec3& to, core::Real L, core::Real radius) {
    // The rounded difference of the squares is within 5 epsilon L^2 of the exact one
    // for a radius up to the box, and beyond it the sign is never in doubt. So a
    // larger difference has the right sign.
    const core::Real x = minimum_image_distance(from.x, to.x, L);
    const core::Real y = minimum_image_distance(from.y, to.y, L);
    const core::Real z = minimum_image_distance(from.z, to.z, L);
    const core::Real difference = x * x + y * y + z * z - radius * radius;
    const core::Real margin =
        8.0 * std::numeric_limits<core::Real>::epsilon() * (L * L);
    if (difference > margin) return 1;
    if (difference < -margin) return -1;

    detail::ExactSquaredDistance exact(from, to, L);
    exact.negative.add_square(radius);
    return exact.positive.compare(exact.negative);
}

// -1, 0 or +1 as lhs is closer to the origin than rhs, as far or farther.
inline int minimum_image_distances_compare(
    const core::Vec3& origin, const core::Vec3& lhs, const core::Vec3& rhs, core::Real L) {
    detail::ExactSquaredDistance left(origin, lhs, L);
    detail::ExactSquaredDistance right(origin, rhs, L);
    left.positive.add_accumulator(right.negative);
    left.negative.add_accumulator(right.positive);
    return left.positive.compare(left.negative);
}

// The exact squared distance rounded once to 53 bits, for sorting. Rounding is
// monotone, so different keys give the order of the distances; equal keys do not
// decide it. Zero is {0, 0}.
inline core::detail::ExactBinary64PositiveDyadic minimum_image_squared_distance_key(
    const core::Vec3& from, const core::Vec3& to, core::Real L) {
    const detail::ExactSquaredDistance exact(from, to, L);
    if (exact.positive.compare(exact.negative) == 0) return {};
    return exact.positive.positive_difference(exact.negative);
}

inline int minimum_image_squared_distance_keys_compare(
    const core::detail::ExactBinary64PositiveDyadic& lhs,
    const core::detail::ExactBinary64PositiveDyadic& rhs) noexcept {
    if (lhs.mantissa != 0.0 && rhs.mantissa != 0.0 && lhs.exponent != rhs.exponent) {
        return lhs.exponent < rhs.exponent ? -1 : 1;
    }
    return lhs.mantissa < rhs.mantissa ? -1 : lhs.mantissa > rhs.mantissa ? 1 : 0;
}

} // namespace math
} // namespace hyowon
