#include "hyowon/runtime/simulation_runner.hpp"

#include "hyowon/ic/distributed_snapshot_ingest.hpp"
#include "hyowon/ic/initial_conditions.hpp"
#include "hyowon/io/durable_publication.hpp"
#include "hyowon/io/parallel_snapshot_io.hpp"
#include "hyowon/io/restart_checkpoint_io.hpp"
#include "hyowon/io/snapshot_io.hpp"
#include "hyowon/runtime/mpi_collective_stage.hpp"
#include "hyowon/validation/conservation_checks.hpp"
#include "hyowon/validation/force_balance_diagnostics.hpp"
#include "hyowon/validation/force_energy_work.hpp"
#include "hyowon/validation/layzer_irvine_timeline.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef HYOWON_HAS_MPI
#include <mpi.h>
#endif

namespace hyowon::runtime {
namespace {

// What the minima and maxima of a memory sample are.
constexpr std::array<const char*, 4> memory_fields{
    "current_rss_bytes", "peak_rss_bytes", "owned_particles", "ghost_particles"};

#if defined(__linux__)
constexpr const char* memory_source = "linux_proc_self_status_vmrss_vmhwm";
#elif defined(__APPLE__)
constexpr const char* memory_source = "darwin_mach_task_resident_and_rusage_ru_maxrss";
#else
constexpr const char* memory_source = "unavailable";
#endif

core::Real compute_runtime_force_balance(
    core::ParticleStore& particles, int mpi_size) {
    validation::ForceSums local{};
    std::vector<validation::ForceSums> rank_sums;
    run_mpi_stage(mpi_size, "Force-balance summation", [&] {
        local = validation::force_sums(
            [&](std::size_t index) { return particles.mass_at(index); },
            particles.get_accelerations_x(),
            particles.get_accelerations_y(),
            particles.get_accelerations_z());
        rank_sums.assign(static_cast<std::size_t>(mpi_size), local);
    });
#ifdef HYOWON_HAS_MPI
    if (mpi_size > 1) {
        MPI_Allgather(
            local.data(), 4, MPI_LONG_DOUBLE,
            rank_sums.data(), 4, MPI_LONG_DOUBLE, MPI_COMM_WORLD);
    }
#endif
    return validation::force_balance_residual(validation::add_force_sums(rank_sums));
}

} // namespace

SimulationRunner::SimulationRunner(
    const config::SimulationParameters& config,
    time::TimeStepper schedule,
    io::RunArtifactLayout artifact_layout,
    const RuntimeContext& runtime_context)
    : config_(config),
      runtime_context_(runtime_context),
      cosmo_model_(config.get_cosmology()),
      drift_kick_(cosmo_model_),
      mesh_geom_(config.get_box().L, config.get_box().N_mesh),
      domain_decomp_(
          config,
          runtime_context_.rank(),
          runtime_context_.size()),
      artifact_layout_(std::move(artifact_layout)),
      stepper_(std::move(schedule)) {}

void SimulationRunner::initialize_force_solver() {
    record_memory_sample("runner_before_solver");
    // These constructors prepare only local objects. Collective FFT planning
    // begins later, so agree on their success first.
    run_mpi_stage(runtime_context_.size(), "Force solver setup", [&] {
        switch (config_.solver_kind()) {
        case config::SolverKind::PM:
            pm_solver_ = std::make_unique<gravity::PMSolver>(
                mesh_geom_,
                mesh::PMForceMethod{0.0, config_.get_gravity().deconvolve_cic},
                config_.get_runtime().mpi_enabled,
                config_.get_memory_policy());
            break;
        case config::SolverKind::TreePM:
            treepm_solver_ = std::make_unique<gravity::TreePMSolver>(
                config_, mesh_geom_);
            break;
        }
    });
    record_memory_sample("runner_after_solver");
}

core::Real SimulationRunner::required_ghost_width() const {
    return config_.solver_kind() == config::SolverKind::TreePM ? config_.r_cut() : 0.0;
}

void SimulationRunner::setup_initial_conditions() {
    if (runtime_context_.size() > 1) {
        if (config_.get_ic().mode != "snapshot") {
            throw std::runtime_error(
                "ic.mode = \"generate\" needs a single MPI rank, because initial "
                "conditions are generated serially. Write them with hyowon_make_ic "
                "and start from that file with ic.mode = \"snapshot\".");
        }
#ifdef HYOWON_HAS_MPI
        ic::load_snapshot_distributed(
            config_,
            domain_decomp_,
            particles_,
            runtime_context_.rank(),
            runtime_context_.size());
#endif
    } else {
        if (config_.get_ic().mode == "snapshot") {
            ic::InitialConditions::load_snapshot(config_, particles_);
        } else {
            initial_condition_evidence_ =
                ic::InitialConditions::generate(config_, cosmo_model_, particles_);
        }
        domain_decomp_.partition_domain(particles_);
    }
    domain_decomp_.exchange_ghosts(particles_, required_ghost_width());
}

void SimulationRunner::initialize() {
    setup_initial_conditions();
    initialize_force_solver();
    record_memory_sample("post_initialization");
}

void SimulationRunner::initialize_from_restart(
    const std::string& filename) {
    const int rank = runtime_context_.rank();
    const int size = runtime_context_.size();

    // A checkpoint keeps only the digest of the source snapshot. Read the
    // snapshot again so that resumed outputs record the same seed, LPT, mesh
    // and spectrum as those of an uninterrupted run.
    ic::InitialConditions::admit_snapshot_provenance(config_, rank, size);
    restart_parent_ = io::read_restart_checkpoint_collective(
        config_, filename, rank, size, particles_, stepper_);

    domain_decomp_.partition_domain(particles_);
    domain_decomp_.exchange_ghosts(particles_, required_ghost_width());
    initialize_force_solver();
    record_memory_sample("post_restart_initialization");

    if (rank == 0) {
        std::cout << "Loaded restart checkpoint at step "
                  << stepper_.current_step()
                  << " and a = " << stepper_.current_a() << "\n";
    }
}

void SimulationRunner::write_snapshot_collective(int snapshot_index) const {
    const core::Real a = stepper_.current_a();
#ifdef HYOWON_HAS_MPI
    if (runtime_context_.size() > 1) {
        io::write_parallel_snapshot(
            config_, particles_, a, snapshot_index, artifact_layout_, restart_parent_);
        return;
    }
#endif
    io::write_snapshot(
        config_, particles_, a, artifact_layout_.snapshot_path(snapshot_index),
        io::ExistingOutput::Refuse, nullptr, restart_parent_);
}

void SimulationRunner::record_memory_sample(std::string_view phase) {
    if (!config_.get_validation().write_diagnostics) return;

    const RuntimeMemoryObservation memory =
        runtime_context_.observe_process_memory();
    constexpr std::size_t fields_per_rank = 5;
    const std::array<std::uint64_t, fields_per_rank> local_fields{
        memory.available ? 1U : 0U,
        memory.current_rss_bytes,
        memory.peak_rss_bytes,
        particles_.num_owned_particles(),
        particles_.num_ghost_particles()};
    std::vector<std::uint64_t> gathered_fields(local_fields.begin(), local_fields.end());
#ifdef HYOWON_HAS_MPI
    if (runtime_context_.size() > 1) {
        gathered_fields.resize(fields_per_rank
            * static_cast<std::size_t>(runtime_context_.size()));
        MPI_Gather(
            local_fields.data(), fields_per_rank, MPI_UINT64_T,
            gathered_fields.data(), fields_per_rank, MPI_UINT64_T,
            0, MPI_COMM_WORLD);
    }
#endif
    if (runtime_context_.rank() != 0) return;

    MemoryTimelineSample sample{
        .step = stepper_.current_step(),
        .scale_factor = stepper_.current_a(),
        .phase = std::string(phase)};
    sample.minima.fill(std::numeric_limits<std::uint64_t>::max());
    const std::size_t gathered_ranks =
        gathered_fields.size() / fields_per_rank;
    for (std::size_t rank = 0; rank < gathered_ranks; ++rank) {
        const std::uint64_t* const fields = &gathered_fields[rank * fields_per_rank];
        const bool available = fields[0] != 0;
        if (available) ++sample.observed_rank_count;
        // The first two fields are the memory of the process.
        for (std::size_t i = available ? 0 : 2; i < memory_fields.size(); ++i) {
            sample.minima[i] = std::min(sample.minima[i], fields[i + 1]);
            sample.maxima[i] = std::max(sample.maxima[i], fields[i + 1]);
        }
    }
    if (sample.observed_rank_count == 0) sample.minima[0] = sample.minima[1] = 0;

    memory_samples_.push_back(std::move(sample));
}

void SimulationRunner::write_memory_timeline() const {
    if (!config_.get_validation().write_diagnostics
        || runtime_context_.rank() != 0) {
        return;
    }

    std::ostringstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.imbue(std::locale::classic());
    out << std::setprecision(17);
    out << "{\n"
        << "  \"schema\": \"hyowon.runtime_memory_timeline\",\n"
        << "  \"rss_source\": \"" << memory_source << "\",\n"
        << "  \"samples\": [\n";
    for (std::size_t i = 0; i < memory_samples_.size(); ++i) {
        const auto& sample = memory_samples_[i];
        out << "    {\"sequence\":" << i
            << ",\"step\":" << sample.step
            << ",\"scale_factor\":" << sample.scale_factor
            << ",\"phase\":\"" << sample.phase << '"'
            << ",\"observed_rank_count\":" << sample.observed_rank_count;
        for (std::size_t field = 0; field < memory_fields.size(); ++field) {
            out << ",\"" << memory_fields[field] << "_min\":" << sample.minima[field]
                << ",\"" << memory_fields[field] << "_max\":" << sample.maxima[field];
        }
        out << "}";
        if (i + 1 != memory_samples_.size()) out << ',';
        out << '\n';
    }
    out << "  ]\n}\n";
    io::publish_text(
        artifact_layout_.diagnostics_directory() / "memory_timeline.json",
        out.str(),
        "runtime memory timeline");
}

void SimulationRunner::run() {
    write_initial_condition_evidence();

    const bool diagnostics_enabled =
        config_.get_validation().write_diagnostics;
    const int size = runtime_context_.size();

    // Printed at the end of a run with several ranks.
    enum TimingPhase : std::size_t {
        ForceRefreshTotal, DomainPartition, GhostExchange, GravitySolve,
        ForceBalance, SnapshotWrite, RestartWrite
    };
    struct PhaseTiming {
        const char* name;
        std::uint64_t samples{0};
        std::chrono::duration<double> total{0.0};
        std::chrono::duration<double> longest{0.0};
    };
    constexpr std::size_t phase_count = 7;
    std::array<PhaseTiming, phase_count> phase_timings{{
        {"force_refresh_total"}, {"domain_partition"}, {"ghost_exchange"}, {"gravity_solve"},
        {"force_balance"}, {"snapshot_write"}, {"restart_write"}}};

    const auto timed = [&](TimingPhase phase, auto&& work) {
        const auto start = std::chrono::steady_clock::now();
        work();
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        PhaseTiming& timing = phase_timings[phase];
        ++timing.samples;
        timing.total += elapsed;
        timing.longest = std::max(timing.longest, elapsed);
    };

    const auto report_phase_timings = [&]() noexcept {
#ifdef HYOWON_HAS_MPI
        if (size == 1) return;
        // Total and longest call; the minimum as the maximum of the negated values.
        std::array<std::array<double, 3>, phase_count> values{};
        for (std::size_t i = 0; i < phase_count; ++i) {
            const double total = phase_timings[i].total.count();
            values[i] = {-total, total, phase_timings[i].longest.count()};
        }
        const bool root = runtime_context_.rank() == 0;
        MPI_Reduce(
            root ? MPI_IN_PLACE : values.data(), values.data(),
            static_cast<int>(3 * phase_count),
            MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (!root) return;

        for (std::size_t i = 0; i < phase_count; ++i) {
            std::cout
                << "RUNTIME_PHASE_TIMING"
                << " phase=" << phase_timings[i].name
                << " ranks=" << size
                << " samples=" << phase_timings[i].samples
                << " total_seconds_min_rank=" << 0.0 - values[i][0]
                << " total_seconds_max_rank=" << values[i][1]
                << " max_call_seconds=" << values[i][2]
                << '\n';
        }
        std::cout.flush();
#endif
    };

    record_memory_sample("run_start");
    // Relative residual of each measured force refresh.
    std::vector<core::Real> force_balance;
    // Whether the next force refresh, and the step it completes, are measured.
    bool sample_due = diagnostics_enabled;

    if (runtime_context_.rank() == 0) {
        std::cout << "Starting KDK leapfrog loop (ranks "
                  << runtime_context_.size()
                  << ", threads/rank "
                  << runtime_context_.thread_count() << ")...\n";
        std::cout.flush();
    }

    // Of the last force refresh, if it was sampled.
    std::optional<gravity::PMEnergies> treepm_long_range;
    const auto refresh_force = [&] {
        // Free the last tree before migration and the meshes need memory.
        if (treepm_solver_) treepm_solver_->retire_consumed_tree();
        if (runtime_context_.mpi_active()) {
            timed(DomainPartition, [&] {
                domain_decomp_.partition_domain(particles_);
            });
            record_memory_sample("post_partition");
            timed(GhostExchange, [&] {
                domain_decomp_.exchange_ghosts(particles_, required_ghost_width());
            });
            record_memory_sample("post_ghost_exchange");
        }

        timed(GravitySolve, [&] {
            if (treepm_solver_) {
                treepm_long_range = treepm_solver_->compute_forces(particles_, sample_due);
                return;
            }
            // The solver adds to the accelerations. The integrator has set them
            // to zero, and rows that migration adds are zero as well.
            pm_solver_->compute_forces_in_place(
                particles_.get_positions_x(),
                particles_.get_positions_y(),
                particles_.get_positions_z(),
                particles_.get_uniform_mass().has_value()
                    ? std::span<const core::Real>{}
                    : particles_.get_masses(),
                particles_.get_uniform_mass(),
                particles_.get_accelerations_x(),
                particles_.get_accelerations_y(),
                particles_.get_accelerations_z(),
                false,
                &pm_deposition_workspace_);
        });
        if (sample_due) {
            timed(ForceBalance, [&] {
                force_balance.push_back(compute_runtime_force_balance(particles_, size));
            });
        }
    };
    const auto force_func = [&] {
        record_memory_sample("force_entry");
        timed(ForceRefreshTotal, refresh_force);
        record_memory_sample("post_force");
    };

    time::LeapfrogIntegrator integrator(
        particles_, drift_kick_, force_func, config_.get_box().L, size);

    std::unique_ptr<validation::ConservationChecks> conservation;
    validation::ConservationState li_state;
    std::vector<validation::LayzerIrvineSampleRecord> li_samples; // on rank 0

    struct EndpointDiagnostic {
        core::Real potential{0.0}; // with the CIC self-energy
        core::Real self{0.0};
        validation::ForceEnergyWorkPoint work{}; // pure PM only
    };
    // Follows the force refresh of the endpoint, which left the potential on the
    // mesh and, for TreePM, the long-range energy and the tree.
    const auto measure_endpoint = [&](core::Real scale_factor) {
        EndpointDiagnostic endpoint;
        if (pm_solver_) {
            const auto pm = pm_solver_->measure_post_force_energy_diagnostics_in_place(
                particles_.get_positions_x(),
                particles_.get_positions_y(),
                particles_.get_positions_z(),
                particles_.get_uniform_mass().has_value()
                    ? std::span<const core::Real>{}
                    : particles_.get_masses(),
                particles_.get_uniform_mass(),
                particles_.get_momenta_x(),
                particles_.get_momenta_y(),
                particles_.get_momenta_z());
            endpoint.potential = pm.potential_energy_comoving / scale_factor;
            endpoint.self = pm.cic_self_energy_comoving / scale_factor;
            const core::Real momentum_force =
                conservation->compute_momentum_force_contraction(particles_);
            endpoint.work = validation::make_force_energy_work_point(
                scale_factor,
                cosmo_model_.H(scale_factor),
                momentum_force,
                pm.directional_potential_energy_comoving,
                pm.directional_cic_self_energy_comoving);
        } else {
            endpoint.potential =
                treepm_long_range->potential_energy_comoving / scale_factor
                + conservation->compute_treepm_short_potential_energy(
                    particles_, treepm_solver_->last_force_tree(), scale_factor);
            endpoint.self = treepm_long_range->cic_self_energy_comoving / scale_factor;
        }
        return endpoint;
    };

    const std::uint64_t diagnostics_cadence = config_.get_validation().cadence_steps;
    if (diagnostics_enabled) {
        run_mpi_stage(size, "Layzer-Irvine diagnostic storage setup", [&] {
            if (runtime_context_.rank() == 0) {
                // At most the multiples of the cadence and the last step.
                li_samples.reserve(
                    (stepper_.num_steps() - stepper_.current_step()) / diagnostics_cadence + 2);
            }
            conservation =
                std::make_unique<validation::ConservationChecks>(config_, size);
        });

        const core::Real a = stepper_.current_a();
        integrator.ensure_force_at(a);
        const EndpointDiagnostic initial = measure_endpoint(a);
        conservation->reset_state(
            particles_, a, initial.potential - initial.self, li_state);
        if (pm_solver_) {
            li_state.sample.force_energy_work =
                validation::ForceEnergyWorkIntervalRecord{.end = initial.work};
        }
    }

    const auto& snapshot_targets =
        config_.get_output().snapshot_scale_factors;
    std::size_t next_snapshot_index = 0;
    while (next_snapshot_index < snapshot_targets.size()
           && snapshot_targets[next_snapshot_index] <= stepper_.current_a()) {
        ++next_snapshot_index;
    }

    bool final_snapshot_written = false;
    const std::uint64_t restart_cadence =
        config_.get_output().restart_cadence_steps;
    // Near the particle lattice its periodic images distort the force. The
    // compensation amplifies them on a mesh of N cells and on every mesh that does
    // not divide N. Without it the force is worse than on a mesh of N cells up to
    // 1.75 cells per spacing. The note measures nothing in this run.
    const std::uint64_t lattice = config_.get_box().N, mesh = config_.get_box().N_mesh;
    const bool deconvolve = config_.get_gravity().deconvolve_cic;
    if (runtime_context_.rank() == 0
        && config_.solver_kind() == config::SolverKind::PM
        && (deconvolve ? mesh == lattice || lattice % mesh != 0
                       : lattice < mesh && 4 * mesh < 7 * lattice)) {
        std::cout << "NOTE: near the initial particle lattice, images of the lattice can cause "
                     "large force errors on this mesh with gravity.deconvolve_cic = "
                  << (deconvolve ? "true" : "false")
                  << ". See \"Force accuracy on a lattice start\" in the user guide.\n";
    }
    // The permission can stay in a configuration by mistake, so its runs name it.
    if (runtime_context_.rank() == 0 && config_.get_gravity().allow_amplified_lattice_images) {
        std::cout << "NOTE: gravity.allow_amplified_lattice_images = true "
                  << (config_.lattice_start_needs_permission()
                          ? "permits a start next to the particle lattice with these settings.\n"
                          : "has no effect in this run.\n");
    }
#ifdef HYOWON_HAS_FFTW_MPI
    if (runtime_context_.rank() == 0 && config_.get_runtime().mpi_enabled
        && config::uses_file_backed_scratch(config_.get_memory_policy().evolution_scratch_mode)) {
        std::cout << "NOTE: memory.evolution_scratch_mode = \"disk\" has no effect with FFTW-MPI: "
                     "its slabs stay in memory.\n";
    }
#endif
    if (restart_cadence == 0 && runtime_context_.rank() == 0) {
        std::cout << "Periodic checkpoints disabled (output.restart_cadence_steps = 0).\n";
        if (config_.get_memory_policy().low_memory_checkpoints) {
            std::cout << "NOTE: memory.low_memory_checkpoints = true has no effect without checkpoints.\n";
        }
    }

    while (const auto step = stepper_.next_step()) {
        // From here on the epoch and the number of the end of this step. The
        // number counts from the start of the run, so a restarted run samples
        // the same steps.
        const core::Real current_a = stepper_.current_a();
        const std::size_t current_step = stepper_.current_step();
        const bool last_step = current_step == stepper_.num_steps();
        sample_due = diagnostics_enabled
            && (current_step % diagnostics_cadence == 0 || last_step);
        core::Real step_drift = integrator.step(*step);

#ifdef HYOWON_HAS_MPI
        if (size > 1) {
            MPI_Allreduce(
                MPI_IN_PLACE, &step_drift, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        }
#endif
        if (!peak_drift_ || step_drift > peak_drift_->value) {
            peak_drift_ = PeakDrift{step_drift, current_a, current_step};
        }

        if (sample_due) {
            const EndpointDiagnostic endpoint = measure_endpoint(current_a);
            conservation->evaluate_layzer_irvine(
                particles_, current_a, endpoint.potential, endpoint.self, li_state);
            auto& sample = li_state.sample;
            sample.step = current_step;
            if (pm_solver_) {
                validation::update_force_energy_work(
                    endpoint.work, sample.delta_ln_a, sample.residual,
                    *sample.force_energy_work);
            }
            if (runtime_context_.rank() == 0) {
                li_samples.push_back(sample);
            }
        }

        if (current_step % 10 == 0 && runtime_context_.rank() == 0) {
            // A stream of its own keeps the short numbers out of the other lines.
            std::ostringstream progress;
            progress << "Step " << current_step
                     << " | a = " << std::fixed
                     << std::setprecision(4) << current_a
                     << " | z = " << (1.0 / current_a - 1.0);
            if (sample_due) {
                const auto& sample = li_state.sample;
                progress << " | K = " << std::scientific
                         << std::setprecision(3) << sample.kinetic_energy
                         << " W = " << sample.potential_energy_pair
                         << " | LI |resid|/max(|K|,|W|) = " << sample.ratio;
            }
            std::cout << progress.str() << std::endl;
        }

        const bool snapshot_due = next_snapshot_index < snapshot_targets.size()
            && current_a == snapshot_targets[next_snapshot_index];
        const bool checkpoint_due = restart_cadence > 0 && current_step % restart_cadence == 0;
        // Endpoint diagnostics have consumed the potential. The next kick
        // only needs the accelerations, which stay in the particle store.
        if (snapshot_due || last_step
            || (checkpoint_due && config_.get_memory_policy().low_memory_checkpoints)) {
            if (pm_solver_) {
                pm_deposition_workspace_.release();
                pm_solver_->retire_output_grids();
            }
        }
        if (snapshot_due) {
            timed(SnapshotWrite, [&] {
                write_snapshot_collective(static_cast<int>(next_snapshot_index));
            });
            record_memory_sample("post_snapshot");
            final_snapshot_written = last_step;
            ++next_snapshot_index;
        }

        if (checkpoint_due) {
            timed(RestartWrite, [&] {
                io::write_restart_checkpoint_collective(
                    config_, particles_, stepper_, artifact_layout_.restart_base_path(),
                    runtime_context_.rank(), size);
            });
            record_memory_sample("post_restart_checkpoint");
        }
    }

    // Of the measured steps; missing if there was none.
    std::optional<core::Real> li_max_ratio;
    if (diagnostics_enabled && runtime_context_.rank() == 0) {
        if (li_samples.empty()) {
            std::cout
                << "Layzer-Irvine measurement unavailable: no "
                   "post-initialization evolution step contributed a sample.\n";
        } else {
            const auto& largest = *std::max_element(
                li_samples.begin(), li_samples.end(),
                [](const auto& a, const auto& b) { return a.ratio < b.ratio; });
            li_max_ratio = largest.ratio;
            std::cout
                << "Layzer-Irvine max |residual|/max(|K|,|W|) over current execution segment = "
                << largest.ratio
                << " from " << li_samples.size() << " samples at step "
                << largest.step
                << " (a=" << largest.scale_factor_end << ")\n";
        }
    }

    if (runtime_context_.rank() == 0) {
        if (diagnostics_enabled) {
            std::cout
                << "Force-balance residual over current execution segment: final = "
                << force_balance.back()
                << ", max = " << *std::max_element(force_balance.begin(), force_balance.end())
                << ", samples = " << force_balance.size() << '\n';
        }

        if (peak_drift_) {
            std::cout
                << "Peak pre-wrap KDK drift over current execution segment = "
                << peak_drift_->value
                << " Mpc/h; /mean-spacing = "
                << peak_drift_->value / config_.d_mean()
                << "; /PM-cell = "
                << peak_drift_->value
                    / (config_.get_box().L / config_.get_box().N_mesh)
                << '\n';
        }
    }

    if (!final_snapshot_written) {
        const std::size_t final_snapshot_index = next_snapshot_index > 0
                && snapshot_targets[next_snapshot_index - 1] == stepper_.current_a()
            ? next_snapshot_index - 1 : next_snapshot_index;
        timed(SnapshotWrite, [&] {
            write_snapshot_collective(static_cast<int>(final_snapshot_index));
        });
        record_memory_sample("post_snapshot");
    }

    // The timeline is a diagnostic product. It is written after the final
    // snapshot so that a failure to write it (disk full, quota) cannot cost
    // the science output. The failure is still agreed across the ranks and
    // rethrown.
    run_mpi_stage(size, "Layzer-Irvine timeline publication", [&] {
        if (diagnostics_enabled && runtime_context_.rank() == 0) {
            validation::write_layzer_irvine_timeline_atomic(
                li_samples, diagnostics_cadence,
                artifact_layout_.layzer_irvine_timeline_path());
        }
    });

    record_memory_sample("terminal");

    if (diagnostics_enabled) {
        run_mpi_stage(size, "Validation report publication", [&] {
            write_validation_report(force_balance, li_max_ratio);
        });
    }
    run_mpi_stage(size, "Runtime memory timeline publication", [&] {
        write_memory_timeline();
    });

    report_phase_timings();
}

} // namespace hyowon::runtime
