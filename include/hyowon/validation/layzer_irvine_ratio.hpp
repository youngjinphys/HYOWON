// Scale-invariant normalization for the in-run Layzer-Irvine measurement.
#pragma once

#include "hyowon/core/types.hpp"

#include <algorithm>
#include <cmath>

namespace hyowon::validation {

// Zero for a residual of zero, also if both energies vanish. Another residual is
// then infinitely larger than they are.
inline core::Real layzer_irvine_ratio(
    core::Real residual,
    core::Real kinetic_energy,
    core::Real potential_energy) {
    return residual == 0.0 ? 0.0
        : std::abs(residual)
            / std::max(std::abs(potential_energy), std::abs(kinetic_energy));
}

} // namespace hyowon::validation
