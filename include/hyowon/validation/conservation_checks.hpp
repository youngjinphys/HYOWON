// Conservation measurements.
// PM uses its unfiltered mesh operator for W. TreePM adds, on the force tree,
// the short-range pair correction (softened total minus Gaussian long range,
// shifted to zero at r_cut). That sum uses no opening angle, so the
// Layzer-Irvine residual stays sensitive to the opening-angle error of the force.
#pragma once

#include "hyowon/core/particle_store.hpp"
#include "hyowon/config/simulation_parameters.hpp"
#include "hyowon/gravity/octree.hpp"
#include "hyowon/math/deterministic_sum.hpp"
#include "hyowon/validation/layzer_irvine_timeline.hpp"

namespace hyowon {
namespace validation {

struct ConservationState {
    math::CompensatedSum source_integral;
    // The last sample. reset_state() sets only what the next one starts from.
    LayzerIrvineSampleRecord sample;
};

class ConservationChecks {
public:
    // The energies are collective over the `mpi_size` ranks of MPI_COMM_WORLD.
    ConservationChecks(const config::SimulationParameters& config, int mpi_size);

    core::Real compute_kinetic_energy(
        const core::ParticleStore& particles,
        core::Real current_a) const;

    // Exact local-tree short-pair energy; stable IDs count each global unordered
    // pair once, requiring current r_cut ghosts under MPI.
    core::Real compute_treepm_short_potential_energy(
        const core::ParticleStore& particles,
        const gravity::Octree& treepm_force_tree,
        core::Real current_a) const;

    // Sum over owned particles of m_i p_i . g_i. Under MPI the returned scalar
    // is accumulated in rank order; it is a measurement of the current force
    // state and does not alter acceleration storage.
    core::Real compute_momentum_force_contraction(
        const core::ParticleStore& particles) const;

    // Take the sample at current_a from the raw potential energy and the CIC self
    // energy: every field but the step and the force-energy work.
    void evaluate_layzer_irvine(
        const core::ParticleStore& particles,
        core::Real current_a,
        core::Real potential_energy_raw,
        core::Real cic_self_energy,
        ConservationState& state) const;

    void reset_state(
        const core::ParticleStore& particles,
        core::Real current_a,
        core::Real current_W,
        ConservationState& state) const;

private:
    config::SimulationParameters config_;
    int mpi_size_{1};
};

} // namespace validation
} // namespace hyowon
