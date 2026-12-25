// Offline halo bulk properties from snapshot phase space and explicit FoF membership.
#pragma once

#include "hyowon/core/particle_store.hpp"
#include "hyowon/core/types.hpp"
#include "hyowon/halo/fof_membership.hpp"

#include <cstddef>

namespace hyowon::analysis {

struct HaloDerivedProperties {
    std::size_t halo_id{0};
    std::size_t particle_count{0};
    core::Real mass{0.0};
    core::Vec3 center_of_mass{};
    core::Vec3 mean_momentum{};
    core::Vec3 mean_velocity{};

    // Mass-weighted Cartesian peculiar-velocity dispersion and quadrature sum.
    core::Vec3 velocity_dispersion{};
    core::Real velocity_dispersion_3d{0.0};

    // Sum m*dx_comoving x (v_pec-mean_v); physical angular momentum adds factor a.
    core::Vec3 angular_momentum_comoving{};
    core::Vec3 specific_angular_momentum_comoving{};

    core::Real rms_radius_comoving{0.0};
    core::Real max_radius_comoving{0.0};
};

class HaloDerivedPropertyAnalyzer {
public:
    // FoF supplies connectivity only; bulk quantities come from retained phase
    // space. The members are distinct owned particles in ascending order of ID,
    // at least one; box_size and scale_factor are positive and finite.
    static HaloDerivedProperties compute(
        const core::ParticleStore& particles,
        const halo::FoFMembership& membership,
        core::Real box_size,
        core::Real scale_factor);
};

} // namespace hyowon::analysis
