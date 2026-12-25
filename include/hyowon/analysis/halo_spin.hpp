// Exact-member Bullock spin on a periodic spherical-overdensity aperture.
#pragma once

#include "hyowon/core/particle_store.hpp"
#include "hyowon/core/types.hpp"

#include <cstddef>
#include <span>
#include <string>

namespace hyowon::analysis {

struct SpinResult {
    std::string status{"not_computed"};
    // Bullock et al. 2001: lambda'=J/(sqrt(2) M V R), V^2=GM/R.
    core::Real bullock_lambda{0.0};

    bool computed() const noexcept { return status == "computed"; }
};

// The members, in any order, are the particles within r_delta of center,
// mass_delta their mass. Positions and center are in [0,L)^3.
SpinResult compute_spin(
    const core::ParticleStore& particles,
    const core::Vec3& center,
    core::Real r_delta,
    core::Real mass_delta,
    core::Real box_size,
    core::Real scale_factor,
    std::span<const std::size_t> members);

} // namespace hyowon::analysis
