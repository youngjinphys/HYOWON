#pragma once

#include "hyowon/core/particle_store.hpp"
#include "hyowon/core/types.hpp"

#include <cstddef>
#include <vector>

namespace hyowon {
namespace analysis {

struct FieldCrossBin {
    std::size_t shell_index{0};
    core::Real k_low{0.0};
    core::Real k_mean{0.0};
    core::Real k_high{0.0};
    core::Real p_a{0.0};
    core::Real p_b{0.0};
    core::Real p_cross{0.0};

    // Direct shell mean of |delta_B-delta_A|^2, not reconstructed from powers.
    core::Real p_delta{0.0};

    // Relative metrics require non-zero reference power; use the explicit flag.
    core::Real delta_p_fraction{0.0};
    core::Real transfer_amplitude_ratio{0.0};
    core::Real e_delta{0.0};
    bool relative_metrics_defined{false};

    // Raw estimator is not clamped to [-1,1]; undefined zero-denominator cases
    // are distinguished from represented r=0 and any Cauchy excess is published.
    core::Real r{0.0};
    bool correlation_defined{false};
    core::Real absolute_cauchy_excess{0.0};
    std::size_t mode_count{0};
};

struct FieldComparisonOptions {
    int num_bins{0};

    bool interlaced{false};

    // Largest wavenumber in units of the fundamental one, 2 pi / L; at most the
    // Nyquist radius mesh_size / 2.
    core::Real max_radius{0.0};
};

struct FieldComparisonSummary {
    std::vector<FieldCrossBin> bins;

    // Residual/reference RMS is defined only for positive reference RMS.
    core::Real normalized_residual{0.0};
    bool normalized_residual_defined{false};
    core::Real residual_rms{0.0};
    core::Real reference_rms{0.0};
    core::Real k_fundamental{0.0};
    core::Real k_nyquist{0.0};
    core::Real evaluated_k_max{0.0};
};

// The reference particles are released once their field is built. The two stores
// must be distinct objects.
FieldComparisonSummary compare_fields(
    core::Real box_size,
    int mesh_size,
    core::ParticleStore&& reference,
    const core::ParticleStore& candidate,
    const FieldComparisonOptions& options);

} // namespace analysis
} // namespace hyowon
