#include "hyowon/ic/initial_conditions.hpp"
#include "hyowon/core/particle_admission.hpp"
#include "hyowon/ic/realised_ic_checks.hpp"
#include "hyowon/ic/realised_ic_evidence.hpp"
#include "hyowon/ic/linear_power_spectrum.hpp"
#include "hyowon/ic/random_field.hpp"
#include "hyowon/ic/lpt_displacement.hpp"
#include "hyowon/io/snapshot_io.hpp"
#include "hyowon/math/mpi_exact_nonnegative_sum.hpp"
#include "hyowon/mesh/mesh_geometry.hpp"
#include "hyowon/runtime/log_line.hpp"
#include "hyowon/runtime/mpi_collective_stage.hpp"
#include "hyowon/runtime/mpi_string_broadcast.hpp"
#include "hyowon/runtime/raw_scratch_buffer.hpp"
#include "hyowon/runtime/real_scratch_buffer.hpp"
#include "hyowon/runtime/thread_policy.hpp"

#include <array>
#include <complex>
#include <iostream>
#include <memory>
#include <numeric>
#include <span>

namespace hyowon {
namespace ic {

InitialConditions::AdmittedSnapshot InitialConditions::open_snapshot(
    const config::SimulationParameters& config) {
    const auto& ic = config.get_ic();
    io::VerifiedSnapshotSource source(
        ic.snapshot_file,
        ic.expected_snapshot_sha256);
    io::SnapshotDescriptor descriptor = io::read_snapshot_descriptor(source);
    io::require_snapshot_initial_condition_match(config, descriptor);
    return {std::move(source), std::move(descriptor)};
}

void InitialConditions::publish_snapshot_provenance(
    const config::SimulationParameters& config,
    const std::string& sha256,
    const std::string& run_metadata_json,
    int size) {
    std::string root_sha256 = runtime::broadcast_string_collective(
        sha256, size, "source-IC SHA-256");
    std::string root_run_metadata_json = runtime::broadcast_string_collective(
        run_metadata_json, size, "source-IC RunMetadataJson");
    config.set_verified_snapshot_ic_provenance(
        std::move(root_sha256), std::move(root_run_metadata_json));
}

void InitialConditions::load_snapshot(
    const config::SimulationParameters& config,
    core::ParticleStore& particles) {
    const AdmittedSnapshot snapshot = open_snapshot(config);
    const auto& [source, descriptor] = snapshot;
    if (descriptor.unevolved_ic) config.require_permitted_lattice_start();

    core::ParticleStore candidate = io::read_snapshot_particles(
        source.hdf5_file_id(), descriptor, config.get_box().L, 0,
        static_cast<std::size_t>(config.num_particles()));

    // Hash the file again: a change during the read is refused.
    source.verify_unchanged();

    if (!descriptor.uniform_mass()) {
        io::require_total_mass(
            math::exact_nonnegative_sum(
                candidate.num_owned_particles(), candidate.get_masses(), std::nullopt),
            config.get_cosmology().omega_m, config.get_box().L, config.get_box().N);
    }

    publish_snapshot_provenance(
        config, source.sha256(), descriptor.run_metadata_json, 1);

    // Publish only after every check has passed.
    particles = std::move(candidate);

    std::cout << "Successfully ingested " << particles.num_owned_particles()
              << " particles from snapshot IC file '" << config.get_ic().snapshot_file
              << "' at a = " << descriptor.scale_factor << ".\n";
}

void InitialConditions::admit_snapshot_provenance(
    const config::SimulationParameters& config,
    int rank,
    int size) {
    if (config.get_ic().mode != "snapshot") return;

    std::string sha256;
    std::string run_metadata_json;
    runtime::run_mpi_stage(
        size, "Distributed restart source-IC descriptor admission", [&] {
        if (rank != 0) return;
        AdmittedSnapshot snapshot = open_snapshot(config);
        snapshot.source.verify_unchanged();
        sha256 = snapshot.source.sha256();
        run_metadata_json = std::move(snapshot.descriptor.run_metadata_json);
    });
    publish_snapshot_provenance(config, sha256, run_metadata_json, size);
}

std::string InitialConditions::generate(
    const config::SimulationParameters& config,
    const cosmology::CosmologyModel& cosmo,
    core::ParticleStore& particles) {
    const std::size_t N =
        static_cast<std::size_t>(config.get_box().N);
    const std::size_t ic_mesh =
        static_cast<std::size_t>(config.ic_mesh_per_dimension());
    const core::Real L = config.get_box().L;
    const std::size_t total_particles =
        static_cast<std::size_t>(config.num_particles());

    ExactFourierEvidence exact_evidence;
    RealisedICSummary realised;
    core::ParticleStore candidate;
    {
        // The particles are built in `candidate`, so that a failure leaves
        // those of the caller as they are: directly in memory mode, from the
        // scratch file after the checks in disk mode.
        const bool file_backed_state = config::uses_file_backed_scratch(
            config.get_memory_policy().ic_scratch_mode);
        std::unique_ptr<runtime::RealScratchBuffer> state;
        std::array<std::span<core::Real>, 3> position;
        std::array<std::span<core::Real>, 3> momentum;
        const auto materialize_candidate = [&] {
            candidate.set_uniform_mass(config.particle_mass());
            candidate.resize(total_particles);
            const auto ids = candidate.get_ids();
            std::iota(ids.begin(), ids.end(), core::ParticleId{0});
        };
        const auto candidate_position = [&] {
            return std::array{
                candidate.get_positions_x(),
                candidate.get_positions_y(),
                candidate.get_positions_z()};
        };
        const auto candidate_momentum = [&] {
            return std::array{
                candidate.get_momenta_x(),
                candidate.get_momenta_y(),
                candidate.get_momenta_z()};
        };

        if (file_backed_state) {
            state = std::make_unique<runtime::RealScratchBuffer>(
                6 * total_particles,
                config.get_memory_policy().ic_scratch_mode,
                config.get_memory_policy().scratch_directory,
                "generated_ic_particle_state");
            for (std::size_t axis = 0; axis < 3; ++axis) {
                position[axis] = {
                    state->data() + axis * total_particles, total_particles};
                momentum[axis] = {
                    state->data() + (axis + 3) * total_particles, total_particles};
            }
        } else {
            materialize_candidate();
            position = candidate_position();
            momentum = candidate_momentum();
        }

        const core::Real dx = L / static_cast<core::Real>(N);
        const auto announce_phase = [](const char* phase) {
            runtime::log_line("[ic] phase=", phase);
        };
        announce_phase("lattice_initialization");
#ifdef HYOWON_HAS_OPENMP
        #pragma omp parallel for collapse(3) schedule(static) \
            if(runtime::should_use_host_parallel_team(total_particles))
#endif
        for (std::size_t i = 0; i < N; ++i) {
            for (std::size_t j = 0; j < N; ++j) {
                for (std::size_t k = 0; k < N; ++k) {
                    const std::size_t particle_index =
                        (i * N + j) * N + k;
                    position[0][particle_index] = static_cast<core::Real>(i) * dx;
                    position[1][particle_index] = static_cast<core::Real>(j) * dx;
                    position[2][particle_index] = static_cast<core::Real>(k) * dx;
                    momentum[0][particle_index] = 0.0;
                    momentum[1][particle_index] = 0.0;
                    momentum[2][particle_index] = 0.0;
                }
            }
        }

        {
            LinearPowerSpectrum pk(config);
            const mesh::MeshGeometry ic_geometry(L, ic_mesh);
            // Plan only the active IC mesh; an evolution-mesh plan would add
            // unrelated provenance and a large transient allocation.
            mesh::FFTBackend ic_fft(
                ic_geometry, config.get_memory_policy().ic_scratch_mode,
                config.get_memory_policy().scratch_directory);
            announce_phase("random_fourier_field");
            runtime::RawScratchBuffer density_storage(
                ic_geometry.complex_size() * sizeof(std::complex<core::Real>),
                config.get_memory_policy().ic_scratch_mode,
                config.get_memory_policy().scratch_directory,
                "generated_ic_density_k", true);
            auto* const density_data =
                static_cast<std::complex<core::Real>*>(density_storage.data());
            RandomField::generate(config, pk, ic_geometry, density_data);
            mesh::ComplexField density_k(
                density_data, ic_geometry.complex_size(),
                mesh::external_mesh_storage);

            announce_phase("exact_fourier_evidence");
            exact_evidence = summarize_generated_fourier_realisation(
                config, pk, density_k);

            announce_phase("lpt_displacement");
            LPTDisplacement::apply_to_arrays(
                config, cosmo, ic_fft, density_k, position, momentum);
        }

        announce_phase("structural_full_population_validation");
        realised = summarize_realised_lattice_ic(N, L, position, momentum);

        if (file_backed_state) {
            announce_phase("particle_state_materialization");
            materialize_candidate();
            const auto out_position = candidate_position();
            const auto out_momentum = candidate_momentum();

#ifdef HYOWON_HAS_OPENMP
            #pragma omp parallel for schedule(static) \
                if(runtime::should_use_host_parallel_team(total_particles))
#endif
            for (std::size_t index = 0; index < total_particles; ++index) {
                for (std::size_t axis = 0; axis < 3; ++axis) {
                    out_position[axis][index] = position[axis][index];
                    out_momentum[axis][index] = momentum[axis][index];
                }
            }
        }
    }

    core::require_admitted_particles(
        candidate, L, 1.0 / (1.0 + config.get_time().z_start), "Generated");

    // Publish only after particle state and evidence are complete so failures
    // leave caller-owned outputs unchanged.
    std::string evidence = realised_ic_evidence_json(config, realised, exact_evidence);
    particles = std::move(candidate);

    std::cout << "Successfully generated " << total_particles
              << " particles using " << config.get_ic().lpt_order
              << "LPT at z = " << config.get_time().z_start
              << " on temporary IC mesh " << ic_mesh << "^3"
              << " (evolution PM mesh " << config.get_box().N_mesh
              << "^3).\n"
              << "Realised IC structural diagnostics: displacement_rms="
              << realised.displacement_rms_Mpc_h
              << " Mpc/h, displacement_max="
              << realised.displacement_max_Mpc_h
              << " Mpc/h, momentum_rms=" << realised.momentum_rms
              << ", momentum_max=" << realised.momentum_max
              << ", forward_cell_edge_determinant_nonpositive_count="
              << realised.forward_cell_edge_determinant_nonpositive_count << ".\n";
    return evidence;
}

} // namespace ic
} // namespace hyowon
