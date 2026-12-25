#pragma once

#include "hyowon/core/exact_binary64_norm.hpp"
#include "hyowon/core/types.hpp"
#include "hyowon/math/exact_binary64_product_sum.hpp"

#include <algorithm>
#include <cmath>

namespace hyowon::math {

// sqrt(lhs * rhs) of finite positive numbers, rounded once to the nearest
// binary64 value.
inline core::Real exact_geometric_mean(core::Real lhs, core::Real rhs) {
    return detail::nearest_binary64(
        std::sqrt(lhs) * std::sqrt(rhs), std::min(lhs, rhs), std::max(lhs, rhs),
        [&](core::Real a, core::Real b) {
            // 4 * lhs * rhs against (a + b)^2.
            core::detail::ExactBinary64SquareAccumulator product;
            core::detail::ExactBinary64SquareAccumulator square;
            for (int term = 0; term < 4; ++term) product.add_product(lhs, rhs);
            square.add_square(a);
            square.add_square(b);
            square.add_product(a, b);
            square.add_product(a, b);
            return product.compare(square);
        });
}

} // namespace hyowon::math
