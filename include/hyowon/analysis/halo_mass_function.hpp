#pragma once

#include "hyowon/core/types.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace hyowon {
namespace analysis {

struct HaloMassFunctionBin {
    core::Real mass_low{0.0};
    core::Real mass_high{0.0};
    core::Real mass_geometric_mean{0.0};
    std::size_t count{0};

    // dn/dlnM in inverse simulation-volume units.
    core::Real number_density_per_ln_mass{0.0};
    core::Real poisson_error_per_ln_mass{0.0};
};

struct HaloMassFunctionResult {
    core::Real volume{0.0};
    core::Real delta_ln_mass{0.0};
    std::size_t input_halo_count{0};
    std::size_t underflow_count{0};
    std::size_t overflow_count{0};
    std::vector<HaloMassFunctionBin> bins;
};

// Positive finite masses in a box with the size of a snapshot. Empty catalogs
// are valid. Logarithmic bins over
// [min_mass, max_mass]; the last one includes max_mass. The error is
// sqrt(N)/(V*dlnM) only and does not model cosmic variance.
HaloMassFunctionResult compute_halo_mass_function(
    std::span<const core::Real> halo_masses,
    core::Real box_size,
    core::Real min_mass,
    core::Real max_mass,
    int num_bins);

} // namespace analysis
} // namespace hyowon
