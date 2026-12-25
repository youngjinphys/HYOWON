#include "hyowon/validation/conservation_checks.hpp"

#include "hyowon/core/loop_failure.hpp"
#include "hyowon/cosmology/units.hpp"
#include "hyowon/gravity/force_split.hpp"
#include "hyowon/math/conservative_axis_extent.hpp"
#include "hyowon/math/deterministic_sum.hpp"
#include "hyowon/math/mpi_rank_order_sum.hpp"
#include "hyowon/math/periodic_box.hpp"
#include "hyowon/runtime/mpi_collective_stage.hpp"
#include "hyowon/validation/layzer_irvine_ratio.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#ifdef HYOWON_HAS_MPI
#include <mpi.h>
#endif

namespace hyowon {
namespace validation {

namespace {

long double treepm_short_pair_kernel_sum_for_target(
    const core::ParticleStore& particles,
    const gravity::Octree& tree,
    const gravity::ForceSplitKernel& split,
    std::size_t target_index,
    core::Real box_size,
    std::vector<gravity::OctreeIndex>& stack) {
    const auto& nodes = tree.get_nodes();
    const auto& particle_indices = tree.get_particle_indices();
    const auto ids = particles.get_ids();
    const core::Vec3 target_position = particles.position(target_index);
    const core::Real target_mass = particles.mass_at(target_index);

    stack.assign(1, 0);

    math::CompensatedSum sum;
    while (!stack.empty()) {
        const gravity::OctreeNode& node =
            nodes[static_cast<std::size_t>(stack.back())];
        stack.pop_back();
        if (math::PeriodicTreeCutoffCube(
                target_position,
                node.geometric_center,
                core::Real{0.5} * node.side_length,
                split.cutoff_radius(),
                box_size).outside()) {
            continue;
        }

        if (node.is_leaf_node()) {
            for (std::size_t position = node.particle_begin;
                 position < node.particle_end;
                 ++position) {
                const std::size_t source_index = static_cast<std::size_t>(
                    particle_indices[position]);
                if (ids[source_index] <= ids[target_index]) continue;

                const core::Vec3 displacement = math::minimum_image_displacement(
                    target_position, particles.position(source_index), box_size);
                // The pairs of the tree walk.
                if (!(displacement.norm_squared()
                        < split.cutoff_radius() * split.cutoff_radius())) {
                    continue;
                }

                const long double term =
                    static_cast<long double>(target_mass)
                    * static_cast<long double>(particles.mass_at(source_index))
                    * static_cast<long double>(
                        split.short_range_potential_correction(displacement.norm()));
                sum.add(term);
            }
            continue;
        }

        for (gravity::OctreeIndex child = 0; child < node.child_count(); ++child) {
            stack.push_back(node.first_child + child);
        }
    }
    return sum.value();
}

} // namespace

ConservationChecks::ConservationChecks(
    const config::SimulationParameters& config, int mpi_size)
    : config_(config), mpi_size_(mpi_size) {}

core::Real ConservationChecks::compute_treepm_short_potential_energy(
    const core::ParticleStore& particles,
    const gravity::Octree& treepm_force_tree,
    core::Real current_a) const {
    long double local_pair_kernel_sum = 0.0L;
    runtime::run_mpi_stage(mpi_size_, "TreePM short-potential local traversal", [&] {
        const gravity::ForceSplitKernel split(
            config_.r_s(), config_.r_cut(), config_.eps(), config_.softening_kernel());

        constexpr std::size_t targets_per_block = 4096;
        const std::size_t owned = particles.num_owned_particles();
        std::vector<long double> block_sums(
            (owned + targets_per_block - 1) / targets_per_block);
        core::LoopFailure failure;
        // The cost of a block follows the local density. The sums are combined in
        // block order below, so the schedule cannot change the result.
#ifdef HYOWON_HAS_OPENMP
        #pragma omp parallel for schedule(dynamic, 1) if(block_sums.size() > 1)
#endif
        for (std::size_t block = 0; block < block_sums.size(); ++block) {
            failure.run(block, [&] {
                std::vector<gravity::OctreeIndex> stack;
                stack.reserve(treepm_force_tree.traversal_stack_bound());
                const std::size_t begin = block * targets_per_block;
                const std::size_t end = std::min(owned, begin + targets_per_block);
                math::CompensatedSum sum;
                for (std::size_t target = begin; target < end; ++target) {
                    sum.add(treepm_short_pair_kernel_sum_for_target(
                        particles,
                        treepm_force_tree,
                        split,
                        target,
                        config_.get_box().L,
                        stack));
                }
                block_sums[block] = sum.value();
            });
        }
        failure.rethrow();
        math::CompensatedSum sum;
        for (const long double block_sum : block_sums) sum.add(block_sum);
        local_pair_kernel_sum = sum.value();
    });

    const long double global_pair_kernel_sum = math::mpi_rank_order_sum(
        local_pair_kernel_sum, mpi_size_, "TreePM short-potential pair sum");
    return static_cast<core::Real>(
        -static_cast<long double>(cosmology::units::G)
            * global_pair_kernel_sum
            / static_cast<long double>(current_a));
}

core::Real ConservationChecks::compute_kinetic_energy(
    const core::ParticleStore& particles,
    core::Real current_a) const {
    const auto px = particles.get_momenta_x();
    const auto py = particles.get_momenta_y();
    const auto pz = particles.get_momenta_z();
    core::Accum local = 0.0;
    runtime::run_mpi_stage(mpi_size_, "Conservation kinetic energy", [&] {
        local = math::deterministic_blocked_sum(
            particles.num_owned_particles(), [&](std::size_t i) {
                return 0.5 * particles.mass_at(i)
                    * (px[i] * px[i] + py[i] * py[i] + pz[i] * pz[i]);
            });
    });
    const long double a = current_a;
    return static_cast<core::Real>(
        math::mpi_rank_order_sum(local, mpi_size_, "Conservation kinetic energy") / (a * a));
}

void ConservationChecks::reset_state(
    const core::ParticleStore& particles,
    core::Real current_a,
    core::Real current_W,
    ConservationState& state) const {
    state = {};
    auto& sample = state.sample;
    sample.scale_factor_end = current_a;
    sample.kinetic_energy = compute_kinetic_energy(particles, current_a);
    sample.initial_energy = sample.kinetic_energy + current_W;
    sample.source = 2.0 * sample.kinetic_energy + current_W;
}

void ConservationChecks::evaluate_layzer_irvine(
    const core::ParticleStore& particles,
    core::Real current_a,
    core::Real potential_energy_raw,
    core::Real cic_self_energy,
    ConservationState& state) const {
    auto& sample = state.sample;
    sample.scale_factor_start = sample.scale_factor_end;
    sample.scale_factor_end = current_a;
    sample.kinetic_energy = compute_kinetic_energy(particles, current_a);
    sample.potential_energy_raw = potential_energy_raw;
    sample.cic_self_energy = cic_self_energy;
    sample.potential_energy_pair = potential_energy_raw - cic_self_energy;
    sample.source_start = sample.source;
    sample.source = 2.0 * sample.kinetic_energy + sample.potential_energy_pair;
    const long double previous_a = sample.scale_factor_start;
    sample.delta_ln_a = static_cast<core::Real>(
        std::log1p((current_a - previous_a) / previous_a));

    math::CompensatedSum& integral = state.source_integral;
    integral.add(0.5L * sample.delta_ln_a
        * (static_cast<long double>(sample.source_start) + sample.source));
    const long double energy =
        static_cast<long double>(sample.kinetic_energy) + sample.potential_energy_pair;
    sample.residual = static_cast<core::Real>(
        (energy - sample.initial_energy) + integral.value());
    sample.ratio = layzer_irvine_ratio(
        sample.residual, sample.kinetic_energy, sample.potential_energy_pair);
    sample.integrated_source = static_cast<core::Real>(integral.value());
}

} // namespace validation
} // namespace hyowon
