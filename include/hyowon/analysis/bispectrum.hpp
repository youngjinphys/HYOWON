// Equilateral periodic-box bispectrum using logarithmic k shells and inverse-FFT
// closed-triad contractions. B_raw is the CIC-grid diagnostic. For uniform mass,
// B_corrected deconvolves primary CIC windows and subtracts an approximate
// continuum Poisson term using ordered-triad participation and corrected P(k).
// Both signal and shot aliases remain; test mesh and k convergence.
#pragma once

#include "hyowon/core/particle_store.hpp"
#include "hyowon/core/types.hpp"

#include <vector>

namespace hyowon {
namespace analysis {

struct BispectrumBin {
    core::Real k_mean{0.0};
    core::Real B_raw{0.0};
    core::Real B_corrected{0.0};

    // Store the FFTW floating estimate of the exact integer ordered-triad count
    // and its nearest-integer residual.
    core::Real closed_triad_count_estimate{0.0};
    core::Real closed_triad_integer_residual{0.0};
};

struct BispectrumOptions {
    int num_k_bins{0};
    core::Real max_k_fraction_nyquist{0.0};
};

// Needs particles of uniform mass and max_k_fraction_nyquist in (0, 2/3):
// cubing an unpadded inverse FFT closes wavevectors modulo the mesh size, and
// below 2/3 no wrapped sum is counted as a triad.
std::vector<BispectrumBin> compute_equilateral_bispectrum(
    core::Real box_size,
    int mesh_size,
    const core::ParticleStore& particles,
    const BispectrumOptions& options);

} // namespace analysis
} // namespace hyowon
