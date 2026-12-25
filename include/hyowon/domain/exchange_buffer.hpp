#pragma once

#include "hyowon/core/types.hpp"

#include <algorithm>
#include <tuple>
#include <vector>

namespace hyowon {
namespace domain {

// The MPI datatype of both particle records relies on their layout: core::Real
// fields and then the ID.

// Full phase-space ownership-transfer record. Migration must preserve momentum,
// so no field is optional here.
struct ExchangeParticle {
    core::Real x{0.0};
    core::Real y{0.0};
    core::Real z{0.0};
    core::Real px{0.0};
    core::Real py{0.0};
    core::Real pz{0.0};
    core::Real mass{0.0};
    core::ParticleId id{0};
};

struct RoutedExchangeParticle {
    int destination_rank{0};
    ExchangeParticle particle;
};

// Read-only TreePM source record. Ghosts are not integrated on the receiving
// rank, so momentum is absent; mass remains explicit in transport and may use
// uniform storage after receipt.
struct GhostExchangeParticle {
    core::Real x{0.0};
    core::Real y{0.0};
    core::Real z{0.0};
    core::Real mass{0.0};
    core::ParticleId id{0};
};

struct RoutedGhostExchangeParticle {
    int destination_rank{0};
    GhostExchangeParticle particle;
};

// Deterministic order: destination rank, then stable particle ID.
template <class RoutedRecord>
void sort_routed(std::vector<RoutedRecord>& routed) {
    std::sort(routed.begin(), routed.end(), [](const auto& lhs, const auto& rhs) {
        return std::tie(lhs.destination_rank, lhs.particle.id)
            < std::tie(rhs.destination_rank, rhs.particle.id);
    });
}

} // namespace domain
} // namespace hyowon
