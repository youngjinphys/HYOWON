#pragma once

#include "hyowon/core/types.hpp"
#include "hyowon/config/simulation_parameters.hpp"

#include <vector>

namespace hyowon {
namespace cosmology {

class CosmologyModel {
public:
    // The growth start epoch and ln(a) step follow from binary64 precision and
    // the RK4 order.
    explicit CosmologyModel(const config::CosmologyParams& params);

    core::Real H(core::Real a) const;
    core::Real Omega_m(core::Real a) const;

    // Linear growth D1 and logarithmic derivative f1=d ln D1/d ln a, for a <= 1,
    // where the growth table ends.
    core::Real D1(core::Real a) const;
    core::Real f1(core::Real a) const;

    // Second-order Lagrangian growth D2 and
    // f2=d ln |D2|/d ln a. D2 is negative for the growing EdS convention.
    core::Real D2(core::Real a) const;
    core::Real f2(core::Real a) const;

private:
    config::CosmologyParams params_;

    struct GrowthPoint {
        core::Real a;
        core::Real D1;
        core::Real f1;
        core::Real D2;
        core::Real f2;
    };
    std::vector<GrowthPoint> growth_table_;

    void precompute_growth_table();

    // Components 0 to 3 are D1, f1, D2 and f2.
    core::Real interpolate_component(core::Real a, int component) const;
};

} // namespace cosmology
} // namespace hyowon
