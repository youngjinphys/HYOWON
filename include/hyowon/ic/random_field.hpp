#pragma once

#include "hyowon/core/types.hpp"
#include "hyowon/config/simulation_parameters.hpp"
#include "hyowon/ic/linear_power_spectrum.hpp"
#include "hyowon/mesh/mesh_geometry.hpp"

#include <complex>

namespace hyowon {
namespace ic {

class RandomField {
public:
    // Construct the complex_size() elements at `data`, which may be raw storage.
    // The IC mesh may differ from the evolution mesh; integer mode addressing
    // preserves shared representable modes across mesh choices.
    static void generate(
        const config::SimulationParameters& config,
        const LinearPowerSpectrum& pk,
        const mesh::MeshGeometry& geometry,
        std::complex<core::Real>* data);
};

} // namespace ic
} // namespace hyowon
