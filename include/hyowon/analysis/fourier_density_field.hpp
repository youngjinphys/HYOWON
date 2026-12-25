#pragma once

#include "hyowon/core/particle_store.hpp"
#include "hyowon/core/types.hpp"
#include "hyowon/mesh/fft_backend.hpp"
#include "hyowon/mesh/mesh_field.hpp"

namespace hyowon {
namespace analysis {

struct FourierDensityField {
    // Dimensionless sum(w_i^2)/sum(w_i)^2, invariant to common mass scaling.
    core::Real mass_square_fraction;
    // CIC density-contrast modes normalized by the number of cells.
    // Interlacing uses a phase-aligned two-grid estimator. On even-mesh
    // Nyquist planes its coefficients are not necessarily Hermitian and
    // must not be treated as general input to a real inverse FFT.
    mesh::ComplexField modes;
};

class FourierDensityBuilder {
public:
    // Box and mesh are those of fft. Fields built with one FFTBackend use the
    // same plan, so equal particles give equal modes. Needs at least one particle
    // and positive finite masses.
    static FourierDensityField build(
        const core::ParticleStore& particles,
        bool interlaced,
        mesh::FFTBackend& fft);
};

} // namespace analysis
} // namespace hyowon
