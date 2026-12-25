#include "hyowon/analysis/halo_mass_function.hpp"

#include "hyowon/analysis/spectral_numeric.hpp"

#include <cmath>

namespace hyowon {
namespace analysis {

HaloMassFunctionResult compute_halo_mass_function(
    std::span<const core::Real> halo_masses,
    core::Real box_size,
    core::Real min_mass,
    core::Real max_mass,
    int num_bins) {
    HaloMassFunctionResult result;
    result.volume = box_size * box_size * box_size;
    const detail::PositiveLogBinGrid grid(min_mass, max_mass, num_bins);
    result.delta_ln_mass =
        detail::stable_positive_log_ratio(max_mass, min_mass)
        / static_cast<core::Real>(num_bins);
    result.input_halo_count = halo_masses.size();
    result.bins.resize(grid.bin_count());
    for (const core::Real mass : halo_masses) {
        const int bin = grid.inclusive_bin_index(mass);
        if (bin >= 0) {
            ++result.bins[static_cast<std::size_t>(bin)].count;
        } else if (mass < min_mass) {
            ++result.underflow_count;
        } else {
            ++result.overflow_count;
        }
    }

    // count / (V dlnM), with the product formed in long double.
    const auto per_volume_and_ln_mass = [&](core::Real value) {
        return static_cast<core::Real>(
            static_cast<long double>(value) / result.volume
            / result.delta_ln_mass);
    };
    for (std::size_t index = 0; index < result.bins.size(); ++index) {
        auto& bin = result.bins[index];
        bin.mass_low = grid.edge(index);
        bin.mass_high = grid.edge(index + 1);
        bin.mass_geometric_mean =
            std::sqrt(bin.mass_low) * std::sqrt(bin.mass_high);
        const core::Real count = static_cast<core::Real>(bin.count);
        bin.number_density_per_ln_mass = per_volume_and_ln_mass(count);
        bin.poisson_error_per_ln_mass = per_volume_and_ln_mass(std::sqrt(count));
    }
    return result;
}

} // namespace analysis
} // namespace hyowon
