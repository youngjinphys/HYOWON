#pragma once

#include "hyowon/core/types.hpp"

namespace hyowon::cosmology {

// Accept flat closure when the binary64 sum of the stored density parameters is
// 1. This admits ordinary decimal input pairs such as 0.3 + 0.7, whose exact sum
// need not be 1.
inline bool has_flat_matter_lambda_closure(
    core::Real omega_m,
    core::Real omega_lambda) {
    return omega_m >= 0.0 && omega_m <= 1.0
        && omega_lambda >= 0.0 && omega_lambda <= 1.0
        && omega_m + omega_lambda == 1.0;
}

} // namespace hyowon::cosmology
