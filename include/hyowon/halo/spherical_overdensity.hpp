// Spherical-overdensity crossings around given centers, in comoving units.
#pragma once

#include "hyowon/core/particle_store.hpp"
#include "hyowon/core/types.hpp"

#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

namespace hyowon::halo {

enum class SOReferenceDensity {
    MeanMatter,
    Critical,
};

std::string_view so_reference_density_name(SOReferenceDensity reference) noexcept;

// Flat matter plus Lambda.
struct SOContext {
    core::Real box_size{0.0};
    core::Real omega_m{0.0};
    core::Real omega_lambda{0.0};
    // Limit on the index, the results and the worker buffers; zero means none.
    std::size_t memory_budget_bytes{0};
};

struct SOCrossing {
    core::Real radius{0.0};
    core::Real mass{0.0};
    std::size_t particle_count{0};
};

core::Real so_reference_density(
    const SOContext& context,
    SOReferenceDensity reference,
    core::Real scale_factor);

// Virial overdensity relative to the critical density, Bryan & Norman (1998).
core::Real bryan_norman_overdensity(
    const SOContext& context,
    core::Real scale_factor);

// One entry per center: the first radius, going outward, at which the mean
// density of the enclosed particles falls to overdensity * reference_density.
// Empty if the innermost shell is already below it, or if there is no crossing
// within half the box.
std::vector<std::optional<SOCrossing>> find_so_crossings(
    const SOContext& context,
    const core::ParticleStore& particles,
    const std::vector<core::Vec3>& centers,
    core::Real reference_density,
    core::Real overdensity);

} // namespace hyowon::halo
