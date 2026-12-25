// The rules for the particles that a run or an analysis starts from.
#pragma once

#include "hyowon/core/particle_store.hpp"

#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>
#include <string>

namespace hyowon {
namespace core {

// Snapshots, checkpoints and generated initial conditions all pass here. With the
// limits on the box and on the total mass, the limit on the velocity components (the
// momentum over the scale factor, in km/s) keeps every energy finite, and the one on
// the mass of a particle (in 1e10 Msun/h) keeps the density and the moments of a halo
// from vanishing.
inline void require_admitted_particles(
    const ParticleStore& particles,
    Real box_size,
    Real scale_factor,
    const std::string& source) {
    const auto require = [&](std::span<const Real> values, auto admitted, const char* rule) {
        if (!std::all_of(values.begin(), values.end(), admitted)) {
            throw std::runtime_error(source + rule);
        }
    };
    for (const auto position : {
             particles.get_positions_x(), particles.get_positions_y(),
             particles.get_positions_z()}) {
        require(position, [=](Real x) { return x >= 0.0 && x < box_size; },
            " coordinates must be finite and lie in the admitted periodic box");
    }
    for (const auto momentum : {
             particles.get_momenta_x(), particles.get_momenta_y(),
             particles.get_momenta_z()}) {
        require(momentum, [=](Real p) { return std::abs(p) <= 1e100 * scale_factor; },
            " velocities must be finite and at most 1e100 km/s");
    }
    const auto uniform_mass = particles.get_uniform_mass();
    require(uniform_mass ? std::span<const Real>(&*uniform_mass, 1) : particles.get_masses(),
        [](Real mass) { return mass >= 1e-100 && std::isfinite(mass); },
        " particle masses must be finite and at least 1e-90 Msun/h");
}

} // namespace core
} // namespace hyowon
