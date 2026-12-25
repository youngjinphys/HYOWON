#pragma once

#include "hyowon/core/types.hpp"

namespace hyowon::mesh {

// Supported PM discretizations:
// - Pure PM: discrete Poisson Laplacian + centered real-space gradient; CIC
//   deconvolution is optional (deconvolve_cic).
// - TreePM long range: continuum -k^2 Green function, Gaussian split, spectral
//   gradient, and W_CIC^-2 compensation for deposition plus interpolation, so
//   it needs deconvolve_cic.
struct PMForceMethod {
    core::Real split_scale{0.0};  // r_s of the TreePM long range, 0 for pure PM
    bool deconvolve_cic{false};

    bool treepm_long_range() const noexcept { return split_scale > 0.0; }
};

} // namespace hyowon::mesh
