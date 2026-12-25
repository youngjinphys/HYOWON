// Particle-lattice Fourier support for internally generated initial conditions.
//
// The force mesh may be finer than the particle lattice.  A particle lattice
// with N cells per axis cannot represent arbitrary force-mesh Fourier modes:
// sampling a mode beyond its Brillouin zone aliases it onto a lower mode.
// These helpers define the conservative, non-aliased cubic support used by
// the generated-IC path.  For even N the Nyquist planes are excluded because
// their odd-derivative convention is not unique on the particle lattice.
#pragma once

#include "hyowon/core/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace hyowon {
namespace ic {

// The wavenumber of a mode, computed in the same way for the range check of the
// spectrum and for the generated modes. The radius is rounded to binary64
// before it is multiplied by the fundamental wavenumber.
inline core::Real represented_mode_wavenumber(
    std::int64_t mode_x,
    std::int64_t mode_y,
    std::int64_t mode_z,
    core::Real fundamental_wavenumber) noexcept {
    const long double mode_squared =
        static_cast<long double>(mode_x) * static_cast<long double>(mode_x)
        + static_cast<long double>(mode_y) * static_cast<long double>(mode_y)
        + static_cast<long double>(mode_z) * static_cast<long double>(mode_z);
    return static_cast<core::Real>(std::sqrt(mode_squared))
        * fundamental_wavenumber;
}

// The modes that generation fills: 0 < |m| with every |m_i| <= max_mode.
inline bool is_generated_mode(
    std::int64_t mode_x,
    std::int64_t mode_y,
    std::int64_t mode_z,
    std::uint64_t max_mode) noexcept {
    const std::int64_t largest = std::max(
        {std::abs(mode_x), std::abs(mode_y), std::abs(mode_z)});
    return largest != 0 && static_cast<std::uint64_t>(largest) <= max_mode;
}

// A real-space quadratic product of two fields with Cartesian support |m|<=K
// has convolution indices p+q.  After transforming back, HYOWON retains only
// |k|<=K.  An aliased contribution to that retained band would require
// p+q-k = s*M for nonzero integer s.  Since |p+q-k|<=3K, the strict condition
// M>3K is sufficient and sharp for the retained projected 2LPT source.  Use a
// division form so the predicate itself cannot overflow while testing 3*K.
inline constexpr bool projected_2lpt_source_mesh_is_alias_free(
    std::uint64_t mesh_per_dimension,
    std::uint64_t max_mode_per_axis) noexcept {
    return mesh_per_dimension != 0
        && max_mode_per_axis <= (mesh_per_dimension - 1U) / 3U;
}

} // namespace ic
} // namespace hyowon
