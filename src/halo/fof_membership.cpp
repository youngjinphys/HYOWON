#include "hyowon/halo/fof_membership.hpp"

#include "hyowon/math/periodic_box.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace hyowon::halo {

std::vector<FoFMembership> find_fof_memberships(
    const core::ParticleStore& particles,
    core::Real box_size,
    core::Real linking_length,
    std::size_t min_particles) {
    if (!std::isfinite(linking_length) || linking_length <= 0.0) {
        throw std::invalid_argument(
            "FoF linking length must be finite and positive");
    }

    const std::size_t particle_count = particles.num_owned_particles();
    const auto particle_ids = particles.get_ids().first(particle_count);

    std::vector<FoFMembership> memberships;
    if (particle_count < min_particles) return memberships;

    // Cells at least as wide as the reach, and at most about one per particle.
    // The margin of the reach is far above the rounding of the cell
    // coordinates, so that no link can skip a cell.
    const core::Real reach = linking_length + 0x1p-30 * box_size;
    const std::size_t n = std::max<std::size_t>(1, static_cast<std::size_t>(std::min(
        box_size / reach, std::cbrt(static_cast<core::Real>(particle_count)))));
    const core::Real width = box_size / static_cast<core::Real>(n);
    const auto axis_cell = [&](core::Real coordinate) {
        return std::min(static_cast<std::size_t>(coordinate / width), n - 1);
    };
    // First cell and number of cells of one axis within reach, modulo n.
    const auto axis_range = [&](core::Real coordinate) {
        const std::size_t center = axis_cell(coordinate);
        const core::Real lower = static_cast<core::Real>(center) * width;
        const core::Real upper = center + 1 == n
            ? box_size
            : static_cast<core::Real>(center + 1) * width;
        const std::size_t below = coordinate - lower <= reach;
        const std::size_t above = upper - coordinate <= reach;
        return std::pair{center + n - below, std::min(n, 1 + below + above)};
    };

    // Ends a list. A snapshot holds fewer than 2^32 particles.
    constexpr std::uint32_t empty = std::numeric_limits<std::uint32_t>::max();
    std::vector<std::uint32_t> head(n * n * n, empty);
    std::vector<std::uint32_t> next(particle_count, empty);
    for (std::size_t particle = 0; particle < particle_count; ++particle) {
        const core::Vec3 position = particles.position(particle);
        const std::size_t cell =
            (axis_cell(position.x) * n + axis_cell(position.y)) * n
            + axis_cell(position.z);
        next[particle] = head[cell];
        head[cell] = static_cast<std::uint32_t>(particle);
    }

    // Breadth-first search of one component after another. A particle
    // leaves its cell list when it is reached, and its next slot becomes
    // its link in the queue, which ends as the list of the members.
    for (std::size_t seed_cell = 0; seed_cell < head.size(); ++seed_cell) {
        while (head[seed_cell] != empty) {
            const std::uint32_t seed = head[seed_cell];
            head[seed_cell] = next[seed];
            next[seed] = empty;
            std::uint32_t tail = seed;
            std::size_t member_count = 1;
            for (std::uint32_t current = seed; current != empty;
                 current = next[current]) {
                const core::Vec3 position =
                    particles.position(current);
                const auto [x_first, x_count] = axis_range(position.x);
                const auto [y_first, y_count] = axis_range(position.y);
                const auto [z_first, z_count] = axis_range(position.z);
                for (std::size_t x = x_first; x < x_first + x_count; ++x)
                for (std::size_t y = y_first; y < y_first + y_count; ++y)
                for (std::size_t z = z_first; z < z_first + z_count; ++z) {
                    std::uint32_t* link = &head[((x % n) * n + y % n) * n + z % n];
                    while (*link != empty) {
                        const std::uint32_t other = *link;
                        std::uint32_t& other_next = next[other];
                        if (math::minimum_image_distance_to_radius_compare(
                                position,
                                particles.position(other),
                                box_size,
                                linking_length) > 0) {
                            link = &other_next;
                            continue;
                        }
                        *link = other_next;
                        other_next = empty;
                        next[tail] = other;
                        tail = other;
                        ++member_count;
                    }
                }
            }
            if (member_count < min_particles) continue;
            std::vector<std::size_t> members;
            members.reserve(member_count);
            for (std::uint32_t member = seed; member != empty;
                 member = next[member]) {
                members.push_back(member);
            }
            std::sort(
                members.begin(), members.end(),
                [&](std::size_t lhs, std::size_t rhs) {
                    return particle_ids[lhs] < particle_ids[rhs];
                });
            memberships.push_back({0, std::move(members)});
        }
    }

    std::sort(
        memberships.begin(),
        memberships.end(),
        [&](const FoFMembership& lhs, const FoFMembership& rhs) {
            if (lhs.particle_indices.size() != rhs.particle_indices.size()) {
                return lhs.particle_indices.size() > rhs.particle_indices.size();
            }
            return particle_ids[lhs.particle_indices.front()]
                < particle_ids[rhs.particle_indices.front()];
        });
    for (std::size_t index = 0; index < memberships.size(); ++index) {
        memberships[index].id = index;
    }
    return memberships;
}

} // namespace hyowon::halo
