// Maximum circular velocity over exact periodic halo members.
#pragma once

#include "hyowon/core/particle_store.hpp"
#include "hyowon/core/types.hpp"

#include <cstddef>
#include <span>

namespace hyowon::analysis {

struct VmaxResult {
    bool computed{false};
    core::Real vmax_km_s{0.0};
    core::Real r_vmax_comoving_Mpc_h{0.0};
};

// Positions and center are in [0,L)^3.
VmaxResult compute_vmax(
    const core::ParticleStore& particles,
    const core::Vec3& center,
    core::Real box_size,
    std::span<const std::size_t> member_indices,
    core::Real scale_factor);

} // namespace hyowon::analysis
