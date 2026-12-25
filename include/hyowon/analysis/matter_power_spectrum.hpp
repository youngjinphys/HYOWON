#pragma once

#include "hyowon/core/particle_store.hpp"

#include <cstddef>
#include <vector>

namespace hyowon {
namespace analysis {

struct PowerSpectrumBin {
    core::Real k_low{0.0};
    core::Real k_mean{0.0};
    core::Real k_high{0.0};
    core::Real p_raw{0.0};
    // p_raw after the requested shot-noise subtraction and the CIC deconvolution.
    core::Real p_corrected{0.0};
    core::Real mean_cic_power_deconvolution_factor{0.0};
    core::Real shot_noise_reference{0.0};
    std::size_t mode_count{0};
};

struct PowerSpectrumOptions {
    int num_bins{0};

    bool subtract_shot_noise{false};
    bool interlaced{false};

    // In units of the mesh Nyquist wavenumber, in (0,1].
    core::Real max_k_fraction_nyquist{0.0};
};

std::vector<PowerSpectrumBin> compute_pk(
    core::Real box_size,
    int mesh_size,
    const core::ParticleStore& particles,
    const PowerSpectrumOptions& options);

} // namespace analysis
} // namespace hyowon
