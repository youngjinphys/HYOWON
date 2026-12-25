#pragma once

#include "hyowon/core/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>

namespace hyowon::mesh {

// k_i dx/2 = pi n_i/N; its value is independent of the box units.
inline long double cic_half_angle(
    std::int64_t mode, std::size_t mesh_size) noexcept {
    return std::numbers::pi_v<long double>
        * static_cast<long double>(mode) / static_cast<long double>(mesh_size);
}

// Per axis, the Poisson noise of a CIC field with its aliases:
// sum_n W^2 = 1 - (2/3) sin^2(k_i dx/2).
inline core::Real cic_poisson_alias_axis(long double half_angle) {
    const core::Real sine = std::sin(static_cast<core::Real>(half_angle));
    return 1.0 - 2.0 / 3.0 * (sine * sine);
}

// CIC contributes sinc^2(k_i dx/2) per axis.
inline long double cic_window_axis(long double half_angle) {
    if (half_angle == 0.0L) return 1.0L;
    // Rounding must not lift the sinc above 1.
    const long double sinc = std::min(
        1.0L, std::abs(std::sin(half_angle) / half_angle));
    return sinc * sinc;
}

} // namespace hyowon::mesh
