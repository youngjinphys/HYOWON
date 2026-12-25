#pragma once

#include "hyowon/config/simulation_parameters.hpp"
#include "hyowon/core/types.hpp"
#include "hyowon/ic/linear_power_spectrum.hpp"
#include "hyowon/ic/realised_ic_checks.hpp"
#include "hyowon/mesh/mesh_field.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace hyowon::ic {

struct RealisedICPowerBin {
    std::size_t shell_index{0};
    core::Real k_low{0.0};
    core::Real k_high{0.0};
    core::Real k_mean{0.0};
    core::Real realised_power{0.0};
    core::Real target_power{0.0};
    core::Real realised_to_target_ratio{0.0};
    std::size_t mode_count{0};
};

struct ExactFourierEvidence {
    LinearPowerNormalizationDiagnostics power_normalization;
    std::vector<RealisedICPowerBin> bins;
};

// Particle-lattice k_f shells over 0<k<k_Ny,particle. Shell i holds the modes
// with i+1 <= |n| < i+2, decided on the integer |n|^2, as far as they were
// generated: ic.max_mode_per_axis restricts them.
ExactFourierEvidence summarize_generated_fourier_realisation(
    const config::SimulationParameters& config,
    const LinearPowerSpectrum& power_spectrum,
    const mesh::ComplexField& density_k);

// The text of initial_conditions.json: the generated modes and the lattice
// structure. hyowon_analyze measures the particle power spectrum.
std::string realised_ic_evidence_json(
    const config::SimulationParameters& config,
    const RealisedICSummary& structural,
    const ExactFourierEvidence& exact);

} // namespace hyowon::ic
