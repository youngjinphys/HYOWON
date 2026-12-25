#include "hyowon/cosmology/cosmology_model.hpp"

#include "hyowon/cosmology/units.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <stdexcept>

namespace hyowon {
namespace cosmology {

namespace {

// sqrt(Omega_m/a^3), the matter term of H(a)/H0 = hypot(matter, sqrt(Omega_lambda)).
core::Real matter_expansion_amplitude(core::Real a, core::Real omega_m) {
    return static_cast<core::Real>(
        static_cast<long double>(std::sqrt(omega_m)) / a / std::sqrt(a));
}

core::Real squared_component_fraction(
    core::Real component,
    core::Real complement) {
    if (component >= complement) {
        const core::Real ratio = complement / component;
        return 1.0 / (1.0 + ratio * ratio);
    }
    const core::Real ratio = component / complement;
    const core::Real ratio_squared = ratio * ratio;
    return ratio_squared / (1.0 + ratio_squared);
}

core::Real growth_ode_start_scale(
    const config::CosmologyParams& params) {
    if (params.omega_lambda == 0.0) return 1.0;

    // The EdS initial state is asymptotic. Choose its epoch by targeting a
    // neglected Lambda/matter ratio of one binary64 epsilon:
    //   (Omega_Lambda/Omega_m) a_start^3 = eps
    // before rounding. When the represented start reaches a=1, use the EdS
    // approximation over the supported interval.
    const long double epsilon = static_cast<long double>(
        std::numeric_limits<core::Real>::epsilon());
    const long double log_start = (
        std::log(epsilon)
        + std::log(static_cast<long double>(params.omega_m))
        - std::log(static_cast<long double>(params.omega_lambda))) / 3.0L;
    return log_start >= 0.0L
        ? 1.0 : static_cast<core::Real>(std::exp(log_start));
}

// For a_start < 1.
std::size_t growth_ode_step_count(core::Real a_start) {
    // A step h ~ eps^(1/5) balances the RK4 truncation O(h^4) with a heuristic
    // accumulated roundoff of O(eps/h). Half of it is used.
    const long double epsilon = static_cast<long double>(
        std::numeric_limits<core::Real>::epsilon());
    const long double target_step = std::pow(epsilon, 1.0L / 5.0L);
    const auto steps = static_cast<std::size_t>(std::ceil(
        -std::log(static_cast<long double>(a_start)) / target_step));
    return 2U * (steps + steps % 2U);
}

// Coupled growth ODE in x=ln(a):
// y = [D1, dD1/dx, D2, dD2/dx].
// D2 uses the standard fastest-growing 2LPT convention, whose EdS limit is
// D2=-(3/7)D1^2.
void growth_ode_rhs(
    core::Real om,
    const core::Real y[4],
    core::Real dydx[4]) {
    const core::Real drag = 2.0 - 1.5 * om;

    dydx[0] = y[1];
    dydx[1] = -drag * y[1] + 1.5 * om * y[0];

    dydx[2] = y[3];
    dydx[3] = -drag * y[3]
        + 1.5 * om * y[2]
        - 1.5 * om * y[0] * y[0];
}

} // namespace

CosmologyModel::CosmologyModel(const config::CosmologyParams& params)
    : params_(params) {
    precompute_growth_table();
}

core::Real CosmologyModel::H(core::Real a) const {
    return units::H0 * std::hypot(
        matter_expansion_amplitude(a, params_.omega_m),
        std::sqrt(params_.omega_lambda));
}

core::Real CosmologyModel::Omega_m(core::Real a) const {
    return squared_component_fraction(
        matter_expansion_amplitude(a, params_.omega_m),
        std::sqrt(params_.omega_lambda));
}

void CosmologyModel::precompute_growth_table() {
    const core::Real a_start = growth_ode_start_scale(params_);
    if (a_start >= 1.0) {
        growth_table_ = {{
            core::Real{1.0},
            core::Real{1.0},
            core::Real{1.0},
            core::Real{-3.0 / 7.0},
            core::Real{2.0},
        }};
        return;
    }

    const std::size_t num_steps = growth_ode_step_count(a_start);
    const core::Real lna_start = std::log(a_start);

    const core::Real h = -lna_start / static_cast<core::Real>(num_steps);

    growth_table_.reserve(num_steps + 1U);
    core::Real y[4] = {
        a_start,
        a_start,
        -(3.0 / 7.0) * a_start * a_start,
        -(6.0 / 7.0) * a_start * a_start,
    };

    const auto append_point = [&](core::Real a_value) {
        growth_table_.push_back({
            a_value,
            y[0],
            y[1] / y[0],
            y[2],
            y[3] / y[2],
        });
    };

    append_point(a_start);
    for (std::size_t step = 0; step < num_steps; ++step) {
        // Derive each grid coordinate from the fixed origin to avoid cumulative roundoff.
        const core::Real lna = lna_start + static_cast<core::Real>(step) * h;
        core::Real k1[4], k2[4], k3[4], k4[4];
        core::Real tmp[4];

        growth_ode_rhs(Omega_m(std::exp(lna)), y, k1);
        for (int j = 0; j < 4; ++j) {
            tmp[j] = y[j] + 0.5 * h * k1[j];
        }
        const core::Real midpoint_omega_m = Omega_m(std::exp(lna + 0.5 * h));
        growth_ode_rhs(midpoint_omega_m, tmp, k2);

        for (int j = 0; j < 4; ++j) {
            tmp[j] = y[j] + 0.5 * h * k2[j];
        }
        growth_ode_rhs(midpoint_omega_m, tmp, k3);

        for (int j = 0; j < 4; ++j) {
            tmp[j] = y[j] + h * k3[j];
        }
        growth_ode_rhs(Omega_m(std::exp(lna + h)), tmp, k4);

        for (int j = 0; j < 4; ++j) {
            y[j] += (h / 6.0) * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]);
        }
        const core::Real next_lna = step + 1U == num_steps
            ? core::Real{0.0}
            : lna_start + static_cast<core::Real>(step + 1U) * h;
        append_point(std::exp(next_lna));
    }

    const core::Real d1_today = growth_table_.back().D1;
    const core::Real d1_today_sq = d1_today * d1_today;
    for (auto& point : growth_table_) {
        point.D1 /= d1_today;
        point.D2 /= d1_today_sq;
    }
}

core::Real CosmologyModel::interpolate_component(
    core::Real a,
    int component) const {
    if (!(a > 0.0 && a <= 1.0)) {
        throw std::out_of_range("The growth table covers scale factors above 0 and up to 1");
    }
    const bool second_order = component >= 2;
    const bool rate = component % 2 == 1;
    const auto D = second_order ? &GrowthPoint::D2 : &GrowthPoint::D1;
    const auto f = second_order ? &GrowthPoint::f2 : &GrowthPoint::f1;

    const GrowthPoint& first = growth_table_.front();
    if (a <= first.a) {
        if (rate) return second_order ? 2.0 : 1.0;
        const core::Real ratio = a / first.a;
        return second_order ? first.D2 * ratio * ratio : first.D1 * ratio;
    }
    // The table ends at a=1 exactly.
    const auto right = std::lower_bound(
        growth_table_.begin(), growth_table_.end(), a,
        [](const GrowthPoint& point, core::Real target) {
            return point.a < target;
        });
    const GrowthPoint& high = *right;
    const GrowthPoint& low = *std::prev(right);
    const core::Real interval = high.a - low.a;
    const core::Real t = (a - low.a) / interval;

    const auto value = rate ? f : D;
    const auto slope = [&](const GrowthPoint& node) {
        if (!rate) return node.*f * node.*D / node.a;
        // Differentiating the cubic for D amplifies node roundoff by a/interval.
        // For f = D'/D, with primes in ln(a), df/da = (D''/D - f^2)/a.
        const core::Real state[4] = {
            node.D1, node.f1 * node.D1, node.D2, node.f2 * node.D2};
        core::Real derivative[4];
        growth_ode_rhs(Omega_m(node.a), state, derivative);
        return (derivative[second_order ? 3 : 1] / node.*D
                - node.*f * node.*f) / node.a;
    };
    const core::Real t2 = t * t;
    const core::Real t3 = t2 * t;
    const core::Real h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    const core::Real h10 = t3 - 2.0 * t2 + t;
    const core::Real h01 = -2.0 * t3 + 3.0 * t2;
    const core::Real h11 = t3 - t2;
    return h00 * low.*value
        + h10 * interval * slope(low)
        + h01 * high.*value
        + h11 * interval * slope(high);
}

core::Real CosmologyModel::D1(core::Real a) const {
    return interpolate_component(a, 0);
}

core::Real CosmologyModel::f1(core::Real a) const {
    return interpolate_component(a, 1);
}

core::Real CosmologyModel::D2(core::Real a) const {
    return interpolate_component(a, 2);
}

core::Real CosmologyModel::f2(core::Real a) const {
    return interpolate_component(a, 3);
}

} // namespace cosmology
} // namespace hyowon
