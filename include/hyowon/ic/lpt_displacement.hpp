#pragma once

#include "hyowon/config/simulation_parameters.hpp"
#include "hyowon/core/types.hpp"
#include "hyowon/cosmology/cosmology_model.hpp"
#include "hyowon/mesh/fft_backend.hpp"
#include "hyowon/mesh/mesh_field.hpp"

#include <array>
#include <span>

namespace hyowon {
namespace ic {

class LPTDisplacement {
public:
    // density_k_field is zero outside the generated modes 0 < |m|, |m_i| <= K.
    // Quadratic projection additionally requires the active FFT size M > 3*K.
    // The field is consumed; 2LPT reuses its storage for the source after the
    // last first-order use. The arrays contain N^3 elements in the same
    // corner-lattice ordering. Their values are not checked here.
    static void apply_to_arrays(
        const config::SimulationParameters& config,
        const cosmology::CosmologyModel& cosmo,
        mesh::FFTBackend& fft,
        mesh::ComplexField& density_k_field,
        const std::array<std::span<core::Real>, 3>& position,
        const std::array<std::span<core::Real>, 3>& momentum);
};

} // namespace ic
} // namespace hyowon
