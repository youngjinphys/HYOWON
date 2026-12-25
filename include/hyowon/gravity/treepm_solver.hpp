#pragma once

#include "hyowon/config/simulation_parameters.hpp"
#include "hyowon/core/particle_store.hpp"
#include "hyowon/gravity/pm_solver.hpp"
#include "hyowon/gravity/tree_walk.hpp"

#include <cstdint>
#include <memory>
#include <optional>

namespace hyowon::gravity {

class TreePMSolver {
public:
    TreePMSolver(
        const config::SimulationParameters& config,
        const mesh::MeshGeometry& geom);

    // Adds the long- and short-range force to the accelerations. The positions
    // lie in [0,L)^3; ghosts are conservative candidates for this rank's slab.
    // The tree applies the represented per-target cutoff. The
    // caller checks that the force is finite. With collect_diagnostics, returns
    // the energies of the long range and prints TREEPM_RUNTIME_DIAGNOSTIC.
    std::optional<PMEnergies> compute_forces(
        core::ParticleStore& particles, bool collect_diagnostics);

    // Release the tree of the last force refresh before the next one, which can
    // move the particles that it refers to between ranks.
    void retire_consumed_tree() noexcept { tree_ = Octree{}; }

    // Source tree from the last successful force refresh, reusable by diagnostics
    // at the unchanged particle state.
    const Octree& last_force_tree() const noexcept {
        return tree_;
    }

private:
    std::unique_ptr<PMSolver> pm_solver_;
    // A copy, so that the solver does not depend on the caller's object.
    config::SimulationParameters config_;

    Octree tree_;

    // Diagnostic-only counter, excluded from numerical state.
    std::uint64_t force_refresh_count_{0};
};

} // namespace hyowon::gravity
