#ifndef HYOWON_GRAVITY_TREE_WALK_HPP
#define HYOWON_GRAVITY_TREE_WALK_HPP

#include "hyowon/gravity/octree.hpp"
#include "hyowon/config/simulation_parameters.hpp"
#include "hyowon/gravity/force_split.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace hyowon {
namespace gravity {

struct TreeWalkDiagnostics {
    std::uint64_t multipole_nodes_accepted{0};
    // Directed target-source calls to the direct pair evaluator.
    std::uint64_t exact_pairs_evaluated{0};

    TreeWalkDiagnostics& operator+=(const TreeWalkDiagnostics& other) noexcept {
        multipole_nodes_accepted += other.multipole_nodes_accepted;
        exact_pairs_evaluated += other.exact_pairs_evaluated;
        return *this;
    }
};

struct TreeWalkStackEntry {
    OctreeIndex node_index{0};
    bool contains_target{false};
};

class TreeWalk {
public:
    // The TreePM short-range force, with the settings of SimulationParameters.
    TreeWalk(const Octree& tree, const core::ParticleStore& particles,
             const config::SimulationParameters& config);

    // Force on an owned particle. The caller reserves traversal_stack_bound()
    // entries in `stack` once; the counts are added to `diagnostics`.
    core::Vec3 force(
        std::size_t target_idx, std::vector<TreeWalkStackEntry>& stack,
        TreeWalkDiagnostics& diagnostics) const;

private:
    const Octree& tree_;
    const core::ParticleStore& particles_;
    const config::SimulationParameters& config_;
    ForceSplitKernel split_;
};

} // namespace gravity
} // namespace hyowon

#endif // HYOWON_GRAVITY_TREE_WALK_HPP
