#pragma once

#include "hyowon/core/exact_binary64_norm.hpp"
#include "hyowon/core/particle_store.hpp"
#include "hyowon/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace hyowon::halo {

// Cell lists over the owned particles of a periodic box. The particle store is
// referenced, not copied, and must stay unchanged. Every position and center
// here is in [0,L)^3, as the snapshot reader admits them.
class PeriodicNeighborIndex {
public:
    PeriodicNeighborIndex(
        const core::ParticleStore& particles,
        core::Real box_size);

    // Bytes held by an index over that many particles.
    static std::size_t storage_bytes(std::size_t particle_count);

    core::Real cell_width() const noexcept { return cell_width_; }

    // Replaces output by the owned particles whose exact periodic distance from
    // center is at most radius, in no particular order.
    void collect_within(
        const core::Vec3& center,
        core::Real radius,
        std::vector<std::size_t>& output) const;

private:
    const core::ParticleStore& particles_;
    core::Real box_size_;
    std::size_t cells_per_dimension_;
    core::Real cell_width_;
    // The first particle of each cell, and the next one of its cell for each
    // particle.
    std::vector<std::uint32_t> heads_;
    std::vector<std::uint32_t> next_;

    std::size_t axis_cell(core::Real coordinate) const;
};

// The key is the exact squared distance from the center, rounded once. It is
// monotone: different keys give the order of the distances, equal keys do not
// decide it.
struct RadialMember {
    core::Vec3 position{};
    core::detail::ExactBinary64PositiveDyadic squared_distance_key{};
    std::size_t particle_index{0};
};

// Exact order of the periodic distances from one center.
class RadialOrder {
public:
    RadialOrder(const core::Vec3& center, core::Real box_size);

    RadialMember member(
        const core::Vec3& position,
        std::size_t particle_index) const;

    // Negative, zero or positive as lhs is closer than, as far as or farther
    // than rhs.
    int compare(const RadialMember& lhs, const RadialMember& rhs) const;
    int compare(const RadialMember& member, core::Real radius) const;

    // Closer first, by index at equal distance.
    bool operator()(const RadialMember& lhs, const RadialMember& rhs) const;

    // Replaces output by the given particles in this order.
    void sort(
        const core::ParticleStore& particles,
        std::span<const std::size_t> particle_indices,
        std::vector<RadialMember>& output) const;

private:
    core::Vec3 center_;
    core::Real box_size_;
};

} // namespace hyowon::halo
