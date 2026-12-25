#pragma once

#include "hyowon/core/types.hpp"
#include "hyowon/math/deterministic_sum.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace hyowon::math {

// Positive nodes, in increasing order, and their weights of a Gauss-Legendre
// rule on [-1, 1] with 2 * Pairs points.
template <std::size_t Pairs>
struct GaussLegendreRule {
    std::array<core::Real, Pairs> nodes;
    std::array<core::Real, Pairs> weights;
};

inline constexpr GaussLegendreRule<8> gauss_legendre_16{
    {0.095012509837637440, 0.28160355077925891, 0.45801677765722739,
     0.61787624440264375, 0.75540440835500303, 0.86563120238783174,
     0.94457502307323258, 0.98940093499164993},
    {0.18945061045506850, 0.18260341504492359, 0.16915651939500254,
     0.14959598881657673, 0.12462897125553387, 0.095158511682492785,
     0.062253523938647893, 0.027152459411754095}};
inline constexpr GaussLegendreRule<4> gauss_legendre_8{
    {0.18343464249564980, 0.52553240991632899, 0.79666647741362674,
     0.96028985649753623},
    {0.36268378337836198, 0.31370664587788729, 0.22238103445337447,
     0.10122853629037626}};

// The rule applied to each of `cells` equal parts of [lower, upper]. Throws if
// binary64 cannot separate the nodes from each other and from the limits.
template <std::size_t Pairs, typename Integrand>
long double gauss_legendre(
    const GaussLegendreRule<Pairs>& rule,
    const Integrand& integrand,
    core::Real lower,
    core::Real upper,
    std::size_t cells,
    std::string_view role) {
    static_assert(Pairs > 0);
    if (!std::isfinite(lower) || !std::isfinite(upper)
        || !(lower < upper) || cells == 0) {
        throw std::invalid_argument(std::string(role) + " invalid quadrature interval or cell count");
    }
    const core::Real cell_width =
        (upper - lower) / static_cast<core::Real>(cells);
    const core::Real half_width = 0.5 * cell_width;
    const auto collapsed = [&] {
        throw std::underflow_error(
            std::string(role) + " quadrature nodes collapsed at binary64 resolution");
    };
    if (!(half_width > 0.0) || !std::isfinite(cell_width)) collapsed();
    CompensatedSum total;
    core::Real previous_cell_right = lower;
    for (std::size_t cell = 0; cell < cells; ++cell) {
        const core::Real center =
            lower + (static_cast<core::Real>(cell) + 0.5) * cell_width;
        std::array<core::Real, Pairs> left{}, right{};
        for (std::size_t index = 0; index < Pairs; ++index) {
            const core::Real offset = half_width * rule.nodes[index];
            left[index] = center - offset;
            right[index] = center + offset;
            if (!(previous_cell_right < left[index] && left[index] < right[index]
                && right[index] < upper)) collapsed();
        }
        for (std::size_t i = 1; i < Pairs; ++i) {
            if (!(left[i] < left[i - 1] && right[i] > right[i - 1])) collapsed();
        }
        previous_cell_right = right.back();
        // Check the represented geometry before evaluating a cell.
        CompensatedSum sum;
        for (std::size_t index = 0; index < Pairs; ++index) {
            const long double left_value = integrand(left[index]);
            const long double right_value = integrand(right[index]);
            if (!std::isfinite(left_value) || !std::isfinite(right_value)) {
                throw std::overflow_error(std::string(role) + " quadrature integrand is nonfinite");
            }
            sum.add(static_cast<long double>(rule.weights[index])
                    * (left_value + right_value));
        }
        total.add(static_cast<long double>(half_width) * sum.value());
    }
    return total.value();
}

// The integral over [lower, upper] for a smooth integrand. The number of cells
// doubles until the 16-point estimate changes by at most one spacing of the
// returned value. The 8/16 rule difference uses the same spacing, with a floor
// of four working-precision epsilons times the result magnitude: even constant
// integrands can give a persistent few-ULP order difference on binary64-only
// long double implementations. These are representation targets, not analytic
// error bounds. The cell limit bounds work; an unsettled estimate is rejected.
template <typename Integrand>
core::Real roundoff_resolved_integral(
    const Integrand& integrand,
    core::Real lower,
    core::Real upper,
    std::string_view role) {
    constexpr std::size_t max_cells = std::size_t{1} << 20;
    long double previous = std::numeric_limits<long double>::quiet_NaN();
    for (std::size_t cells = 1;; cells *= 2) {
        const long double order16 = gauss_legendre(
            gauss_legendre_16, integrand, lower, upper, cells, role);
        const long double order8 = gauss_legendre(
            gauss_legendre_8, integrand, lower, upper, cells, role);
        const auto result = static_cast<core::Real>(order16);
        const core::Real magnitude = std::abs(result);
        const long double spacing =
            std::nextafter(magnitude, std::numeric_limits<core::Real>::infinity()) - magnitude;
        const long double rule_tolerance = std::max<long double>(
            spacing, 4 * std::numeric_limits<long double>::epsilon() * magnitude);
        if (std::abs(order16 - order8) <= rule_tolerance
            && std::abs(order16 - previous) <= spacing) {
            return result;
        }
        previous = order16;
        if (cells == max_cells) {
            throw std::runtime_error(
                std::string(role) + " quadrature did not settle within 2^20 cells");
        }
    }
}

} // namespace hyowon::math
