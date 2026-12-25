#include "hyowon/gravity/octree.hpp"
#include "hyowon/gravity/octree_axis_enclosure.hpp"

#include "hyowon/math/exact_positive_sum.hpp"
#include "hyowon/math/range_safe_weighted_mean.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>

namespace hyowon {
namespace gravity {

namespace {

core::Real outward_enclosing_side(
    long double required_half,
    core::Real nominal_side) {
    const long double required_side = 2.0L * required_half;
    core::Real enclosing = static_cast<core::Real>(required_side);
    if (static_cast<long double>(enclosing) < required_side) {
        enclosing = std::nextafter(
            enclosing,
            std::numeric_limits<core::Real>::infinity());
    }
    return std::max(nominal_side, enclosing);
}

core::Vec3 child_center(
    const core::Vec3& parent_center,
    core::Real offset,
    unsigned int octant) {
    return {
        (octant & 4U)
            ? parent_center.x + offset : parent_center.x - offset,
        (octant & 2U)
            ? parent_center.y + offset : parent_center.y - offset,
        (octant & 1U)
            ? parent_center.z + offset : parent_center.z - offset};
}

struct Cube {
    core::Vec3 center;
    core::Real side;
};

using detail::axis_extent_enclosed;

constexpr std::array axes{&core::Vec3::x, &core::Vec3::y, &core::Vec3::z};

// Set the mass and center of mass of a node from its sources `indices`, and its
// side so that it encloses the cubes member(i), i < count: the sources, with side
// zero, or the children.
template <typename Member>
void finalize_node(
    const core::ParticleStore& particles,
    std::span<const OctreeIndex> indices,
    OctreeNode& node,
    std::size_t count,
    const Member& member) {
    const core::Vec3& center = node.geometric_center;
    long double required_half = 0.0L;
    for (std::size_t i = 0; i < count; ++i) {
        const Cube cube = member(i);
        for (const auto axis : axes) {
            required_half = std::max(
                required_half,
                std::abs(static_cast<long double>(cube.center.*axis)
                    - static_cast<long double>(center.*axis))
                    + 0.5L * static_cast<long double>(cube.side));
        }
    }

    // Compute the node's mass and center from its sources, not from
    // already-rounded child masses and centers, which would make them depend
    // on the partitioning of the tree.
    if (indices.size() == 1) {
        // The exact sum of one mass is that mass, and the exact mean of one
        // position is that position (w x / w = x). The exact mean returns +0
        // for a zero first moment, so -0 becomes +0 here too.
        const OctreeIndex index = indices[0];
        const auto single = [](core::Real x) { return x == 0.0 ? core::Real{0.0} : x; };
        node.mass = particles.mass_at(index);
        node.center_of_mass = {
            single(particles.get_positions_x()[index]),
            single(particles.get_positions_y()[index]),
            single(particles.get_positions_z()[index])};
    } else {
        math::ExactPositiveDoubleSum mass_sum;
        for (const OctreeIndex index : indices) mass_sum.add(particles.mass_at(index));
        const auto mean = [&](std::span<const core::Real> position) {
            return math::range_safe_weighted_mean(
                indices.size(),
                [&](std::size_t i) { return position[indices[i]]; },
                [&](std::size_t i) { return particles.mass_at(indices[i]); },
                mass_sum);
        };
        node.mass = mass_sum.value();
        node.center_of_mass = {
            mean(particles.get_positions_x()),
            mean(particles.get_positions_y()),
            mean(particles.get_positions_z())};
    }

    // Verify the half-width actually used by traversal, including subnormal
    // rounding of side/2.
    const auto encloses = [&](core::Real half) {
        for (std::size_t i = 0; i < count; ++i) {
            const Cube cube = member(i);
            for (const auto axis : axes) {
                if (!axis_extent_enclosed(
                        cube.center.*axis, center.*axis, core::Real{0.5} * cube.side, half)) {
                    return false;
                }
            }
        }
        return true;
    };
    node.side_length = outward_enclosing_side(required_half, node.side_length);
    while (!encloses(core::Real{0.5} * node.side_length)) {
        node.side_length = std::nextafter(
            node.side_length, std::numeric_limits<core::Real>::infinity());
    }
}

// Combine stored child masses, centers and moments by a parallel-axis recurrence.
// Terminal leaves contribute zero internal moment, including cells too small to
// subdivide with distinct sources. Rounded child centers can have a residual
// first moment, and each stored tensor is narrowed to float. The recurrence is
// therefore approximate; visited leaves are still summed pair by pair.
void fill_second_moments(
    const core::TransientVector<OctreeNode>& nodes,
    core::TransientVector<NodeSecondMoment>& moments) {
    moments.resize(nodes.size());
    // Children have larger indices than their parent.
    for (std::size_t index = nodes.size(); index-- > 0;) {
        const OctreeNode& node = nodes[index];
        std::array<core::Real, 6> sum{};
        for (OctreeIndex k = 0; k < node.child_count(); ++k) {
            const OctreeNode& child = nodes[node.first_child + k];
            const NodeSecondMoment& own = moments[node.first_child + k];
            const core::Vec3 d =
                (child.center_of_mass - node.center_of_mass) / node.side_length;
            const std::array about{d.x * d.x, d.y * d.y, d.z * d.z,
                                   d.x * d.y, d.x * d.z, d.y * d.z};
            const core::Real ratio = child.side_length / node.side_length;
            for (std::size_t c = 0; c < sum.size(); ++c) {
                sum[c] += child.mass / node.mass * (about[c] + ratio * ratio * own[c]);
            }
        }
        for (std::size_t c = 0; c < sum.size(); ++c) {
            moments[index][c] = static_cast<float>(sum[c]);
        }
    }
}

} // namespace

std::size_t Octree::maximum_node_count(std::size_t particle_count) {
    if (particle_count == 0) return 0;

    // octree_no_child is reserved as the absent-child sentinel. A tree may use
    // at most that many nodes, with valid indices [0, octree_no_child-1].
    constexpr std::size_t compact_node_limit =
        static_cast<std::size_t>(octree_no_child);
    constexpr std::size_t compact_particle_limit =
        compact_node_limit / 2 + compact_node_limit % 2;
    if (particle_count > compact_particle_limit) {
        throw std::length_error(
            "Single-rank Octree particle count exceeds the compact 2*N-1 topology range");
    }
    return 2 * particle_count - 1;
}

std::size_t Octree::traversal_stack_bound() const noexcept {
    return std::min(
        nodes_.size(),
        std::size_t{1} + 7 * maximum_subdivision_depth_);
}

void Octree::build(
    const core::ParticleStore& particles,
    core::Real box_size,
    TreeMultipole multipole) {
    const std::size_t num_particles = particles.size();
    const std::size_t maximum_nodes = maximum_node_count(num_particles);

    // Existing allocations are reused.
    nodes_.clear();
    second_moments_.clear();
    particle_indices_.clear();
    maximum_subdivision_depth_ = 0;
    if (num_particles == 0) return;

    particle_indices_.resize(num_particles);
    std::iota(particle_indices_.begin(), particle_indices_.end(), OctreeIndex{0});

    // Occupied-child storage and unary-path compression give at most 2*N-1
    // nodes. All are reserved at once, so the vector never grows.
    nodes_.reserve(maximum_nodes);

    OctreeNode& root = nodes_.emplace_back();
    const core::Real middle = core::Real{0.5} * box_size;
    root.geometric_center = {middle, middle, middle};
    root.side_length = box_size;
    root.particle_end = static_cast<OctreeIndex>(num_particles);
    build_recursive(particles, 0, 0);
    if (multipole == TreeMultipole::SecondMoment) {
        fill_second_moments(nodes_, second_moments_);
    }
}

void Octree::build_recursive(
    const core::ParticleStore& particles,
    OctreeIndex node_idx,
    std::size_t depth) {
    // build() has reserved every node, so the reference stays valid.
    OctreeNode& node = nodes_[node_idx];
    const std::array positions{
        particles.get_positions_x(),
        particles.get_positions_y(),
        particles.get_positions_z()};
    const auto indices = std::span(particle_indices_).subspan(
        node.particle_begin, node.particle_end - node.particle_begin);
    const auto finalize_leaf = [&] {
        finalize_node(particles, indices, node, indices.size(), [&](std::size_t i) {
            return Cube{particles.position(indices[i]), 0.0};
        });
    };

    while (true) {
        maximum_subdivision_depth_ = std::max(
            maximum_subdivision_depth_, depth);
        if (indices.size() == 1) return finalize_leaf();

        // Halve the range by x, each half by y and each quarter by z.
        const core::Vec3 center = node.geometric_center;
        std::array<std::size_t, 9> octant_bounds{};
        octant_bounds[8] = indices.size();
        for (std::size_t axis = 0, step = 8; axis < 3; ++axis, step /= 2) {
            const auto position = positions[axis];
            const core::Real middle = center.*axes[axis];
            for (std::size_t low = 0; low < 8; low += step) {
                octant_bounds[low + step / 2] = static_cast<std::size_t>(
                    std::partition(
                        indices.begin() + octant_bounds[low],
                        indices.begin() + octant_bounds[low + step],
                        [&](OctreeIndex particle) { return position[particle] < middle; })
                    - indices.begin());
            }
        }

        std::uint8_t child_mask = 0;
        for (unsigned int octant = 0; octant < 8; ++octant) {
            if (octant_bounds[octant + 1] != octant_bounds[octant]) child_mask |= 1U << octant;
        }

        const core::Real child_side = core::Real{0.5} * node.side_length;
        const core::Real offset = core::Real{0.5} * child_side;
        if (std::any_of(axes.begin(), axes.end(), [&](const auto axis) {
                return center.*axis + offset == center.*axis
                    && center.*axis - offset == center.*axis;
            })) {
            // The next dyadic cell is not distinct in the coordinate
            // representation: the sources form one leaf and act pair by pair.
            return finalize_leaf();
        }

        if (std::has_single_bit(child_mask)) {
            const bool identical = std::all_of(
                positions.begin(), positions.end(), [&](const auto position) {
                    return std::all_of(
                        indices.begin(), indices.end(), [&](OctreeIndex particle) {
                            return position[particle] == position[indices[0]];
                        });
                });
            if (identical) return finalize_leaf();

            // A single occupied child carries no multipole information of its
            // own and only deepens traversal: the node takes its cell.
            node.geometric_center = child_center(
                center, offset, static_cast<unsigned int>(std::countr_zero(child_mask)));
            node.side_length = child_side;
            ++depth;
            continue;
        }

        node.first_child = static_cast<OctreeIndex>(nodes_.size());
        node.child_mask = child_mask;
        for (unsigned int octant = 0; octant < 8; ++octant) {
            if (!node.has_child(octant)) continue;
            OctreeNode& child = nodes_.emplace_back();
            child.particle_begin =
                node.particle_begin + static_cast<OctreeIndex>(octant_bounds[octant]);
            child.particle_end =
                node.particle_begin + static_cast<OctreeIndex>(octant_bounds[octant + 1]);
            child.side_length = child_side;
            child.geometric_center = child_center(center, offset, octant);
        }
        for (OctreeIndex child = 0; child < node.child_count(); ++child) {
            build_recursive(particles, node.first_child + child, depth + 1);
        }
        return finalize_node(particles, indices, node, node.child_count(), [&](std::size_t i) {
            const OctreeNode& child = nodes_[node.first_child + i];
            return Cube{child.geometric_center, child.side_length};
        });
    }
}

} // namespace gravity
} // namespace hyowon
