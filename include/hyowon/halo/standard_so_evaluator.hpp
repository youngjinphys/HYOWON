// The three standard spherical-overdensity masses of a set of seeds.
#pragma once

#include "hyowon/core/particle_store.hpp"
#include "hyowon/core/types.hpp"
#include "hyowon/halo/spherical_overdensity.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

namespace hyowon::halo {

struct SOMassRequest {
    std::string_view name;
    SOReferenceDensity reference_density_kind;
    // Empty selects the Bryan-Norman Delta_vir(a) of the background.
    std::optional<core::Real> fixed_overdensity_threshold;
};

inline constexpr std::array<SOMassRequest, 3> standard_so_mass_requests{{
    {"M200m", SOReferenceDensity::MeanMatter, 200.0},
    {"M200c", SOReferenceDensity::Critical, 200.0},
    {"Mvir_BN98", SOReferenceDensity::Critical, std::nullopt},
}};

struct NamedSOSeed {
    std::size_t candidate_id{0};
    std::size_t deblended_seed_id{0};
    core::ParticleId peak_particle_id{0};
    core::Vec3 center{};
};

struct SOMassMeasurement {
    core::Real reference_density{0.0};
    core::Real overdensity_threshold{0.0};
    std::optional<SOCrossing> crossing;
};

struct StandardSOSeedEvaluation {
    NamedSOSeed seed;
    // In the order of standard_so_mass_requests.
    std::array<SOMassMeasurement, standard_so_mass_requests.size()> measurements;
};

// Keeps the order of the seeds.
std::vector<StandardSOSeedEvaluation> evaluate_standard_so(
    const SOContext& context,
    const core::ParticleStore& particles,
    const std::vector<NamedSOSeed>& seeds,
    core::Real scale_factor);

} // namespace hyowon::halo
