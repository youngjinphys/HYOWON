// T-web classifier on the CIC overdensity mesh, without CIC deconvolution or
// interlacing: T_ij(k;R)=(k_i k_j/k^2) delta(k) exp[-(kR)^2/2], k!=0.
// Count eigenvalues of the represented mesh tensor strictly above the
// represented lambda_threshold (before rounding individual eigenvalues).
// The count labels void/sheet/filament/node.
// On an even mesh, a mixed component is zero if either differentiated axis is at
// Nyquist; diagonal components are retained.
#pragma once

#include "hyowon/core/particle_store.hpp"
#include "hyowon/core/types.hpp"

namespace hyowon {
namespace analysis {

// The radius is finite and not negative, the threshold finite.
struct TidalWebOptions {
    int mesh_size{0};
    core::Real gaussian_smoothing_radius{0.0};
    core::Real lambda_threshold{0.0};
};

// Fractions of the mesh cells with 0, 1, 2 and 3 eigenvalues above threshold.
struct TidalWebSummary {
    core::Real void_volume_fraction{0.0};
    core::Real sheet_volume_fraction{0.0};
    core::Real filament_volume_fraction{0.0};
    core::Real node_volume_fraction{0.0};
};

TidalWebSummary classify_tidal_web(
    core::Real box_size,
    const core::ParticleStore& particles,
    const TidalWebOptions& options);

} // namespace analysis
} // namespace hyowon
