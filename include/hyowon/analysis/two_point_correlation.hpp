// Two-point estimator for a complete uniform periodic cube with r<=L/2.
// The reference is the analytic Euclidean shell measure, not a random catalog.
#pragma once

#include "hyowon/core/types.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace hyowon::analysis {

struct TwoPointOptions {
    core::Real min_radius{0.0};
    core::Real max_radius{0.0};
    int num_bins{0};
    bool logarithmic_bins{false};
};

struct TwoPointBin {
    core::Real radius_low{0.0};
    core::Real radius_high{0.0};
    core::Real radius_midpoint{0.0};
    std::size_t pair_count{0};
    // pair_count over all N(N-1)/2 pairs, and its mean for uniform points.
    core::Real pair_fraction{0.0};
    core::Real expected_pair_probability{0.0};
    core::Real xi{0.0};
};

struct TwoPointResult {
    std::size_t point_count{0};
    std::size_t pair_count_in_range{0};
    std::vector<TwoPointBin> bins;
};

// Throws if max_radius exceeds L/2.
void require_two_point_radius_support(core::Real box_size, core::Real max_radius);

// xi = DD / (N(N-1)/2) / (4*pi*(r_high^3-r_low^3)/(3L^3)) - 1 in bins
// [r_low, r_high). Requires at least two points in [0,L)^3,
// 0 <= min_radius < max_radius <= L/2, and min_radius > 0 for logarithmic bins.
TwoPointResult compute_two_point_correlation(
    std::span<const core::Vec3> points,
    core::Real box_size,
    const TwoPointOptions& options);

} // namespace hyowon::analysis
