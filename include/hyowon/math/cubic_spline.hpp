#pragma once

#include "hyowon/core/types.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace hyowon {
namespace math {

// Natural cubic spline. Two knots give a straight line.
class CubicSpline {
public:
    // At least two knots, at increasing x.
    void build(const std::vector<core::Real>& x, const std::vector<core::Real>& y) {
        const std::size_t n = x.size() - 1;
        std::vector<core::Real> y2(n + 1, 0.0);
        std::vector<core::Real> u(n, 0.0);
        for (std::size_t i = 1; i < n; ++i) {
            const core::Real span = x[i + 1] - x[i - 1];
            const core::Real sig = (x[i] - x[i - 1]) / span;
            const core::Real p = sig * y2[i - 1] + 2.0;
            const core::Real slope_difference =
                (y[i + 1] - y[i]) / (x[i + 1] - x[i])
                - (y[i] - y[i - 1]) / (x[i] - x[i - 1]);
            const long double wide_sig = sig;
            y2[i] = static_cast<core::Real>((wide_sig - 1.0L) / p);
            u[i] = static_cast<core::Real>(
                (static_cast<long double>(slope_difference) / span * 6.0L
                 - wide_sig * u[i - 1]) / p);
        }
        for (std::size_t i = n; i-- > 0;) {
            y2[i] = y2[i] * y2[i + 1] + u[i];
        }

        x_ = x;
        y_ = y;
        y2_ = std::move(y2);
    }

    // x must lie in the range of the knots.
    core::Real interpolate(core::Real x) const {
        const auto khi = static_cast<std::size_t>(
            std::lower_bound(x_.begin() + 1, x_.end() - 1, x) - x_.begin());
        const std::size_t klo = khi - 1;

        const core::Real h = x_[khi] - x_[klo];
        const core::Real a = (x_[khi] - x) / h;
        const core::Real b = (x - x_[klo]) / h;
        return a * y_[klo] + b * y_[khi]
            + ((a * a * a - a) * y2_[klo]
               + (b * b * b - b) * y2_[khi]) * (h * h) / 6.0;
    }

private:
    std::vector<core::Real> x_;
    std::vector<core::Real> y_;
    std::vector<core::Real> y2_;
};

} // namespace math
} // namespace hyowon
