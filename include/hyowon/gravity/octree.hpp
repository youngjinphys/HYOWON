#pragma once

#include "hyowon/core/types.hpp"
#include "hyowon/core/particle_store.hpp"
#include "hyowon/core/transient_mapping.hpp"
#include "hyowon/gravity/tree_multipole.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace hyowon {
namespace gravity {

using OctreeIndex = std::uint32_t;
inline constexpr OctreeIndex octree_no_child =
    std::numeric_limits<OctreeIndex>::max();

struct OctreeNode {
    core::Real mass{0.0};
    core::Vec3 center_of_mass{0.0, 0.0, 0.0};
    core::Vec3 geometric_center{0.0, 0.0, 0.0};

    // Outward-rounded subdivision width encloses every source; exact parent/child
    // factor-of-two width is not guaranteed after construction.
    core::Real side_length{0.0};

    OctreeIndex particle_begin{0};
    OctreeIndex particle_end{0};

    // The child_count() occupied children are packed contiguously in ascending
    // octant order; child_mask maps packed entries to geometric octants.
    OctreeIndex first_child{octree_no_child};
    std::uint8_t child_mask{0};

    bool is_leaf_node() const noexcept { return child_mask == 0; }

    bool has_child(unsigned int octant) const noexcept {
        return (static_cast<unsigned int>(child_mask) & (1U << octant)) != 0;
    }

    OctreeIndex child_count() const noexcept {
        return static_cast<OctreeIndex>(std::popcount(child_mask));
    }
};

class Octree {
public:
    Octree() = default;

    // Subdivide until one source, identical represented coordinates, or no
    // representable child cell remains; there is no bucket size or depth limit.
    // Positions lie in [0, box_size) and masses are positive. Requires
    // round-to-nearest arithmetic with gradual underflow (the simulation runtime
    // checks this on its host threads).
    void build(
        const core::ParticleStore& particles,
        core::Real box_size,
        TreeMultipole multipole);

    const core::TransientVector<OctreeNode>& get_nodes() const { return nodes_; }
    // One entry for each node; empty in a tree built for monopoles.
    const core::TransientVector<NodeSecondMoment>& get_second_moments() const {
        return second_moments_;
    }
    const core::TransientVector<OctreeIndex>& get_particle_indices() const {
        return particle_indices_;
    }

    // Compact non-empty topology has at most 2*N-1 nodes and must fit OctreeIndex.
    static std::size_t maximum_node_count(std::size_t particle_count);

    // Conservative DFS stack bound: at most one path plus seven unvisited siblings
    // per geometric depth, capped by actual node count.
    std::size_t traversal_stack_bound() const noexcept;

private:
    core::TransientVector<OctreeNode> nodes_;
    core::TransientVector<NodeSecondMoment> second_moments_;
    core::TransientVector<OctreeIndex> particle_indices_;
    std::size_t maximum_subdivision_depth_{0};

    void build_recursive(
        const core::ParticleStore& particles,
        OctreeIndex node_idx,
        std::size_t depth);
};

} // namespace gravity
} // namespace hyowon
