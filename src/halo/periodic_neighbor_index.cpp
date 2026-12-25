#include "hyowon/halo/periodic_neighbor_index.hpp"

#include "hyowon/math/periodic_box.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace hyowon::halo {
namespace {

// About one cell per particle.
std::size_t choose_cells_per_dimension(std::size_t particle_count) {
    auto cells = static_cast<std::size_t>(
        std::cbrt(static_cast<core::Real>(particle_count)));
    while (cells * cells * cells > particle_count) --cells;
    while ((cells + 1) * (cells + 1) * (cells + 1) <= particle_count) ++cells;
    return std::max<std::size_t>(1, cells);
}

// Ends a list. A snapshot holds fewer than 2^32 particles.
constexpr std::uint32_t no_particle = std::numeric_limits<std::uint32_t>::max();

} // namespace

PeriodicNeighborIndex::PeriodicNeighborIndex(
    const core::ParticleStore& particles,
    core::Real box_size)
    : particles_(particles),
      box_size_(box_size),
      cells_per_dimension_(
          choose_cells_per_dimension(particles.num_owned_particles())),
      cell_width_(box_size / static_cast<core::Real>(cells_per_dimension_)),
      heads_(cells_per_dimension_ * cells_per_dimension_ * cells_per_dimension_,
             no_particle),
      next_(particles.num_owned_particles()) {
    for (std::size_t particle = 0; particle < next_.size(); ++particle) {
        const core::Vec3 position = particles.position(particle);
        std::uint32_t& head = heads_[
            (axis_cell(position.x) * cells_per_dimension_
             + axis_cell(position.y)) * cells_per_dimension_
            + axis_cell(position.z)];
        next_[particle] = head;
        head = static_cast<std::uint32_t>(particle);
    }
}

std::size_t PeriodicNeighborIndex::storage_bytes(std::size_t particle_count) {
    const std::size_t cells = choose_cells_per_dimension(particle_count);
    return (particle_count + cells * cells * cells) * sizeof(std::uint32_t);
}

std::size_t PeriodicNeighborIndex::axis_cell(core::Real coordinate) const {
    return std::min(
        static_cast<std::size_t>(coordinate / cell_width_),
        cells_per_dimension_ - 1);
}

void PeriodicNeighborIndex::collect_within(
    const core::Vec3& center,
    core::Real radius,
    std::vector<std::size_t>& output) const {
    const std::size_t cells = cells_per_dimension_;
    // Cells first..first+count-1 of one axis, modulo the box. The extra cell on
    // each side covers the rounding of the cell coordinates.
    const auto axis_range = [&](core::Real coordinate) {
        if (radius < 0.5 * box_size_) {
            const auto reach = static_cast<std::size_t>(
                std::ceil(radius / cell_width_)) + 1;
            if (2 * reach + 1 < cells) {
                return std::pair{
                    axis_cell(coordinate) + cells - reach, 2 * reach + 1};
            }
        }
        return std::pair{std::size_t{0}, cells};
    };
    const auto [x_first, x_count] = axis_range(center.x);
    const auto [y_first, y_count] = axis_range(center.y);
    const auto [z_first, z_count] = axis_range(center.z);

    const auto for_each_candidate = [&, x_first = x_first, x_count = x_count,
                                     y_first = y_first, y_count = y_count,
                                     z_first = z_first, z_count = z_count](
                                        const auto& visit) {
        for (std::size_t x = x_first; x < x_first + x_count; ++x) {
            for (std::size_t y = y_first; y < y_first + y_count; ++y) {
                for (std::size_t z = z_first; z < z_first + z_count; ++z) {
                    const std::size_t cell =
                        ((x % cells) * cells + y % cells) * cells + z % cells;
                    for (std::uint32_t particle = heads_[cell];
                         particle != no_particle; particle = next_[particle]) {
                        visit(std::size_t{particle});
                    }
                }
            }
        }
    };

    std::size_t candidate_count = 0;
    for_each_candidate([&](std::size_t) { ++candidate_count; });
    if (output.capacity() < candidate_count) {
        // The old allocation goes first, so that the two are never held together.
        std::vector<std::size_t>{}.swap(output);
        output.reserve(candidate_count);
    }
    output.clear();
    for_each_candidate([&](std::size_t particle) {
        if (math::minimum_image_distance_to_radius_compare(
                center, particles_.position(particle), box_size_, radius) <= 0) {
            output.push_back(particle);
        }
    });
}

RadialOrder::RadialOrder(const core::Vec3& center, core::Real box_size)
    : center_(center), box_size_(box_size) {}

RadialMember RadialOrder::member(
    const core::Vec3& position,
    std::size_t particle_index) const {
    return {
        position,
        math::minimum_image_squared_distance_key(
            center_, position, box_size_),
        particle_index};
}

int RadialOrder::compare(
    const RadialMember& lhs,
    const RadialMember& rhs) const {
    const int relation = math::minimum_image_squared_distance_keys_compare(
        lhs.squared_distance_key, rhs.squared_distance_key);
    if (relation != 0) return relation;
    return math::minimum_image_distances_compare(
        center_, lhs.position, rhs.position, box_size_);
}

int RadialOrder::compare(const RadialMember& member, core::Real radius) const {
    return math::minimum_image_distance_to_radius_compare(
        center_, member.position, box_size_, radius);
}

bool RadialOrder::operator()(
    const RadialMember& lhs,
    const RadialMember& rhs) const {
    const int relation = compare(lhs, rhs);
    return relation != 0
        ? relation < 0
        : lhs.particle_index < rhs.particle_index;
}

void RadialOrder::sort(
    const core::ParticleStore& particles,
    std::span<const std::size_t> particle_indices,
    std::vector<RadialMember>& output) const {
    if (output.capacity() < particle_indices.size()) {
        std::vector<RadialMember>{}.swap(output);
        output.reserve(particle_indices.size());
    }
    output.clear();
    for (const std::size_t particle : particle_indices) {
        output.push_back(member(particles.position(particle), particle));
    }
    std::sort(output.begin(), output.end(), *this);
}

} // namespace hyowon::halo
