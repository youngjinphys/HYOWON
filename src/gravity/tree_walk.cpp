#include "hyowon/gravity/tree_walk.hpp"

#include "hyowon/math/conservative_axis_extent.hpp"

#include <cmath>
#include <optional>

namespace hyowon {
namespace gravity {

namespace {

unsigned int octant_for_position(
    const core::Vec3& position,
    const core::Vec3& center) noexcept {
    unsigned int octant = 0;
    if (!(position.x < center.x)) octant |= 4U;
    if (!(position.y < center.y)) octant |= 2U;
    if (!(position.z < center.z)) octant |= 1U;
    return octant;
}

// Modified Barnes criterion
//
//     r > l/theta + delta,
//
// for the distance r from the target to the center of mass. delta is the L1 offset
// of the center of mass from the geometric center: the nearest source of a lopsided
// node can be much closer than its center of mass. theta = 0 opens every node.
bool offset_mac_accepts(
    const core::Vec3& target_to_center_of_mass,
    const OctreeNode& node,
    core::Real theta) {
    const core::Vec3 offset = node.center_of_mass - node.geometric_center;
    const core::Real required = node.side_length / theta
        + (std::abs(offset.x) + std::abs(offset.y) + std::abs(offset.z));
    return target_to_center_of_mass.norm_squared() > required * required;
}

} // namespace

TreeWalk::TreeWalk(
    const Octree& tree,
    const core::ParticleStore& particles,
    const config::SimulationParameters& config)
    : tree_(tree),
      particles_(particles),
      config_(config),
      split_(config.r_s(), config.r_cut(), config.eps(), config.softening_kernel()) {}

core::Vec3 TreeWalk::force(
    std::size_t target_idx,
    std::vector<TreeWalkStackEntry>& stack,
    TreeWalkDiagnostics& diagnostics) const {
    core::Vec3 force;

    const auto& nodes = tree_.get_nodes();
    const auto& second_moments = tree_.get_second_moments();
    const auto& particle_indices = tree_.get_particle_indices();
    const core::Real L = config_.get_box().L;
    const core::Real r_cut = split_.cutoff_radius();
    const core::Vec3 target_pos = particles_.position(target_idx);

    // A copy, which the loop over the pairs need not load again for each of them.
    const std::optional<core::Real> uniform_mass = particles_.get_uniform_mass();

    stack.assign(1, TreeWalkStackEntry{0, true});

    while (!stack.empty()) {
        const TreeWalkStackEntry entry = stack.back();
        stack.pop_back();

        const OctreeNode& node = nodes[entry.node_index];
        const math::PeriodicTreeCutoffCube cube(
            target_pos, node.geometric_center, 0.5 * node.side_length, r_cut, L);
        if (cube.outside()) continue;

        if (node.is_leaf_node()) {
            for (std::size_t i = node.particle_begin;
                 i < node.particle_end;
                 ++i) {
                const std::size_t source_index = particle_indices[i];
                if (source_index == target_idx) {
                    continue;
                }

                const core::Vec3 pair_dx = math::minimum_image_displacement(
                    target_pos, particles_.position(source_index), L);
                if (!(pair_dx.norm_squared() < r_cut * r_cut)) continue;
                const core::Real mass = uniform_mass
                    ? *uniform_mass : particles_.get_masses()[source_index];
                ++diagnostics.exact_pairs_evaluated;
                force += split_.short_range_acceleration(pair_dx, mass);
            }
        } else {
            // The displacement to the center of mass is needed only here: a
            // leaf is summed pair by pair.
            const core::Vec3 dx = math::minimum_image_displacement(
                target_pos, node.center_of_mass, L);

            // A node stands for its sources as one multipole only if it does
            // not hold the target, the criterion accepts it and none of its
            // sources lies outside the cutoff, where the force jumps.
            const bool multipole_accepted = !entry.contains_target
                && offset_mac_accepts(dx, node, config_.get_gravity().theta)
                && cube.inside();

            if (multipole_accepted) {
                ++diagnostics.multipole_nodes_accepted;
                force += split_.short_range_acceleration(dx, node.mass);
                if (!second_moments.empty()) {
                    force += split_.second_moment_acceleration(
                        dx, node.mass, node.side_length,
                        second_moments[entry.node_index]);
                }
            } else {
                const unsigned int target_octant = entry.contains_target
                    ? octant_for_position(target_pos, node.geometric_center)
                    : 0U;
                OctreeIndex child = node.first_child;
                for (unsigned int octant = 0; octant < 8; ++octant) {
                    if (!node.has_child(octant)) continue;
                    stack.push_back(TreeWalkStackEntry{
                        child++, entry.contains_target && octant == target_octant});
                }
            }
        }
    }

    return force;
}

} // namespace gravity
} // namespace hyowon
