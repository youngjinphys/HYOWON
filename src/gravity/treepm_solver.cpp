#include "hyowon/gravity/treepm_solver.hpp"
#include "hyowon/core/loop_failure.hpp"
#include "hyowon/mesh/pm_force_method.hpp"
#include "hyowon/runtime/mpi_collective_stage.hpp"
#include "hyowon/runtime/thread_policy.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <vector>

#ifdef HYOWON_HAS_MPI
#include <mpi.h>
#endif

namespace hyowon::gravity {
namespace {

void emit_runtime_diagnostic(
    const config::SimulationParameters& config,
    const Octree& tree,
    TreeWalkDiagnostics traversal,
    std::size_t owned,
    std::size_t source_count,
    int mpi_size,
    std::uint64_t refresh_index,
    std::array<double, 3> seconds) {
    constexpr std::array names{
        "owned_particles", "ghost_particles", "tree_nodes", "tree_reserved_bytes"};
    std::array<std::uint64_t, names.size()> minima{
        owned,
        source_count - owned,
        tree.get_nodes().size(),
        tree.get_nodes().capacity() * sizeof(OctreeNode)
            + tree.get_particle_indices().capacity() * sizeof(OctreeIndex)
            + tree.get_second_moments().capacity() * sizeof(NodeSecondMoment)};
    auto maxima = minima;
    int rank = 0;

#ifdef HYOWON_HAS_MPI
    if (mpi_size > 1) {
        const auto reduce = [](void* values, std::size_t count, MPI_Datatype type, MPI_Op op) {
            MPI_Allreduce(
                MPI_IN_PLACE, values, static_cast<int>(count), type, op, MPI_COMM_WORLD);
        };
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        reduce(seconds.data(), seconds.size(), MPI_DOUBLE, MPI_MAX);
        reduce(minima.data(), minima.size(), MPI_UINT64_T, MPI_MIN);
        reduce(maxima.data(), maxima.size(), MPI_UINT64_T, MPI_MAX);
        static_assert(sizeof(traversal) == 2 * sizeof(std::uint64_t));
        reduce(&traversal, 2, MPI_UINT64_T, MPI_SUM);
    }
#endif
    if (rank != 0) return;

    std::ostringstream out;
    out << std::setprecision(std::numeric_limits<core::Real>::max_digits10);
    out << "TREEPM_RUNTIME_DIAGNOSTIC {"
        << "\"force_refresh_index\":" << refresh_index
        << ",\"softening_kernel\":\"" << softening_kernel_name(config.softening_kernel()) << "\""
        << ",\"pm_seconds_max\":" << seconds[0]
        << ",\"tree_build_seconds_max\":" << seconds[1]
        << ",\"short_completion_seconds_max\":" << seconds[2]
        << ",\"theta\":" << config.get_gravity().theta
        << ",\"tree_multipole\":\"" << tree_multipole_name(config.tree_multipole()) << "\""
        << ",\"rank_count\":" << mpi_size;
    for (std::size_t k = 0; k < names.size(); ++k) {
        out << ",\"" << names[k] << "_min\":" << minima[k]
            << ",\"" << names[k] << "_max\":" << maxima[k];
    }
    out << ",\"traversal_multipole_nodes_accepted\":"
        << traversal.multipole_nodes_accepted
        << ",\"traversal_exact_pairs_evaluated\":"
        << traversal.exact_pairs_evaluated
        << ",\"short_range_pairwise_exact\":"
        << (traversal.multipole_nodes_accepted == 0 ? "true" : "false")
        << "}\n";
    std::cout << out.str();
    std::cout.flush();
}

} // namespace

TreePMSolver::TreePMSolver(
    const config::SimulationParameters& config,
    const mesh::MeshGeometry& geom)
    : pm_solver_(std::make_unique<PMSolver>(
          geom,
          mesh::PMForceMethod{config.r_s(), true},
          config.get_runtime().mpi_enabled,
          config.get_memory_policy())),
      config_(config) {}

std::optional<PMEnergies> TreePMSolver::compute_forces(
    core::ParticleStore& particles, bool collect_diagnostics) {
    const std::uint64_t refresh_index = force_refresh_count_++;
    const int mpi_size = runtime::mpi_world_size(config_.get_runtime().mpi_enabled);
    const std::size_t owned = particles.num_owned_particles();
    const std::size_t source_count = particles.size();
    const auto pos_x = particles.get_positions_x().first(owned);
    const auto pos_y = particles.get_positions_y().first(owned);
    const auto pos_z = particles.get_positions_z().first(owned);
    const auto masses = particles.get_uniform_mass().has_value()
        ? std::span<const core::Real>{}
        : particles.get_masses().first(owned);

    const core::Real L = config_.get_box().L;
    std::span<core::Real> ax;
    std::span<core::Real> ay;
    std::span<core::Real> az;
    runtime::run_mpi_stage(mpi_size, "TreePM local force setup", [&] {
        ax = particles.get_accelerations_x().first(owned);
        ay = particles.get_accelerations_y().first(owned);
        az = particles.get_accelerations_z().first(owned);
        pm_solver_->ensure_workspace();
    });

    using Clock = std::chrono::steady_clock;
    const auto stamp = [&] { return collect_diagnostics ? Clock::now() : Clock::time_point{}; };
    const auto pm_start = stamp();
    const std::optional<PMEnergies> pm_energies =
        pm_solver_->compute_forces_in_place(
            pos_x,
            pos_y,
            pos_z,
            masses,
            particles.get_uniform_mass(),
            ax,
            ay,
            az,
            collect_diagnostics);
    // Release completed PM force workspaces before building the next tree.
    // Distributed FFT plan-owned slab buffers remain.
    pm_solver_->retire_output_grids();
    const auto pm_end = stamp();
    Clock::time_point build_start, build_end;

    TreeWalkDiagnostics completed_traversal;
    runtime::run_mpi_stage(mpi_size, "TreePM short-range force completion", [&] {
        build_start = stamp();
        tree_.build(particles, L, config_.tree_multipole());
        build_end = stamp();

        const auto& tree_order = tree_.get_particle_indices();
        TreeWalk tree_walk(tree_, particles, config_);

        // Scheduling only: every target traverses the immutable tree in the
        // same order. The cost of a target varies by more than a factor of ten
        // between voids and halo centres, so a few large chunks per worker
        // leave threads idle at the end of the loop.
        constexpr std::size_t chunks_per_worker = 256;
        const std::size_t chunks = std::min(
            source_count,
            chunks_per_worker * runtime::host_parallel_worker_capacity(source_count));
        std::vector<TreeWalkDiagnostics> traversals(chunks);
        core::LoopFailure failure;
#ifdef HYOWON_HAS_OPENMP
        #pragma omp parallel for schedule(dynamic, 1)
#endif
        for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
            failure.run(chunk, [&] {
                std::vector<TreeWalkStackEntry> stack;
                stack.reserve(tree_.traversal_stack_bound());
                const std::size_t begin = source_count * chunk / chunks;
                const std::size_t end = source_count * (chunk + 1) / chunks;
                TreeWalkDiagnostics traversal;
                for (std::size_t order_position = begin;
                     order_position < end;
                     ++order_position) {
                    const std::size_t particle_index = tree_order[order_position];
                    if (particle_index >= owned) continue; // a ghost
                    const core::Vec3 short_correction =
                        tree_walk.force(particle_index, stack, traversal);
                    ax[particle_index] += short_correction.x;
                    ay[particle_index] += short_correction.y;
                    az[particle_index] += short_correction.z;
                }
                traversals[chunk] = traversal;
            });
        }
        failure.rethrow();
        for (const auto& traversal : traversals) completed_traversal += traversal;
    });

    if (collect_diagnostics) {
        emit_runtime_diagnostic(
            config_,
            tree_,
            completed_traversal,
            owned,
            source_count,
            mpi_size,
            refresh_index,
            {std::chrono::duration<double>(pm_end - pm_start).count(),
             std::chrono::duration<double>(build_end - build_start).count(),
             std::chrono::duration<double>(stamp() - build_end).count()});
    }

    return pm_energies;
}

} // namespace hyowon::gravity
