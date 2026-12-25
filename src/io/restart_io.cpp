#include "hyowon/io/restart_io.hpp"
#include "bounded_text_serialization.hpp"
#include "hyowon/core/particle_admission.hpp"
#include "hyowon/io/content_hash.hpp"
#include "hyowon/io/durable_publication.hpp"
#include "hyowon/io/hdf5_objects.hpp"
#include "hyowon/io/output_schema.hpp"
#include "hyowon/io/restart_state_identity.hpp"

#include <hdf5.h>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace hyowon {
namespace io {
namespace {

constexpr const char* VERIFIED_SNAPSHOT_IC_SHA256 =
    "VerifiedSnapshotICSHA256";
constexpr const char* RESTART_PRODUCT_KIND_ATTRIBUTE = "product_kind";
constexpr const char* RESTART_PRODUCT_KIND = "serial_restart";
constexpr const char* RESTART_DYNAMICS_SHA256_ATTRIBUTE =
    "RestartDynamicsSHA256";
constexpr const char* RESTART_STATE_SHA256_ATTRIBUTE =
    "RestartStateSHA256";

std::string restart_dynamics_descriptor(
    const config::SimulationParameters& config,
    int ranks) {
    return detail::render_bounded_text(
        [&](std::ostream& out) {
            out << "product_kind=serial_restart_dynamics\n";

            detail::KeyValueLines lines{out};
            lines.cosmology_and_box(config);

            const auto& g = config.get_gravity();
            lines.string("gravity_solver", g.solver);
            lines.real("gravity_eps", config.eps());
            lines.real("gravity_theta", g.theta);
            lines.real("gravity_split_scale_cells", g.split_scale_cells);
            lines.flag("gravity_deconvolve_cic", g.deconvolve_cic);
            lines.real("gravity_r_s", config.r_s());
            lines.real("gravity_r_cut", config.r_cut());
            lines.force_variants(config);

            const auto& t = config.get_time();
            lines.real("time_z_start", t.z_start);
            lines.real("time_z_final", t.z_final);
            lines.real("time_delta_ln_a", t.delta_ln_a);
            lines.string("time_step_policy", t.step_policy);

            const auto& ic = config.get_ic();
            lines.string("ic_mode", ic.mode);
            lines.count(
                "ic_lpt_order", static_cast<std::uint64_t>(ic.lpt_order));
            lines.count("ic_seed", ic.seed);
            lines.count(
                "ic_mesh_per_dimension", config.ic_mesh_per_dimension());
            lines.flag("ic_max_mode_per_axis_set", ic.max_mode_per_axis.has_value());
            if (ic.max_mode_per_axis) {
                lines.count("ic_max_mode_per_axis", *ic.max_mode_per_axis);
            }
            lines.string("ic_amplitude_mode", ic.amplitude_mode);
            lines.string("ic_phase_pairing", ic.phase_pairing);
            lines.string(
                "ic_power_spectrum_sha256", ic.power_spectrum_sha256);
            lines.real(
                "ic_power_spectrum_redshift", ic.power_spectrum_redshift);
            lines.string(
                "ic_power_spectrum_fidelity", ic.power_spectrum_fidelity);
            lines.string("ic_snapshot_sha256", config.verified_snapshot_ic_sha256());

            const auto& output = config.get_output();
            lines.count(
                "snapshot_target_count",
                static_cast<std::uint64_t>(
                    output.snapshot_scale_factors.size()));
            for (const core::Real target : output.snapshot_scale_factors) {
                lines.real("snapshot_target", target);
            }

            const auto& runtime = config.get_runtime();
            lines.flag("runtime_mpi_enabled", runtime.mpi_enabled);
            lines.count("runtime_mpi_size", static_cast<std::uint64_t>(ranks));
        });
}

} // namespace

RestartShardRecord write_restart_shard(
    const config::SimulationParameters& config,
    const core::ParticleStore& particles,
    const time::TimeStepper& stepper,
    const std::filesystem::path& path,
    int rank,
    int ranks) {
    DurablePublication publication(path, "restart payload");
    RestartShardRecord record{
        .particle_count = particles.num_owned_particles(),
        .uniform_mass = particles.get_uniform_mass().has_value() ? 1U : 0U};
    {
        const std::string stage = publication.staging_path().string();
        auto file = create_hdf5_file(stage, "create restart " + stage);
        write_attr(
            file.get(), schema::ATTR_SOFTWARE_NAME, std::string(schema::VAL_SOFTWARE_NAME));
        write_attr(
            file.get(), schema::ATTR_RESTART_SCHEMA, schema::VAL_RESTART_SCHEMA);
        write_attr(
            file.get(), RESTART_PRODUCT_KIND_ATTRIBUTE,
            RESTART_PRODUCT_KIND);

        const std::string dynamics_identity = sha256_text(
            restart_dynamics_descriptor(config, ranks));
        const std::string state_sha256 = sha256_restart_state(
            rank, ranks, dynamics_identity, stepper, particles);

        write_attr(
            file.get(), RESTART_DYNAMICS_SHA256_ATTRIBUTE,
            dynamics_identity);
        write_attr(
            file.get(), VERIFIED_SNAPSHOT_IC_SHA256,
            config.verified_snapshot_ic_sha256());
        write_attr(
            file.get(), RESTART_STATE_SHA256_ATTRIBUTE,
            state_sha256);
        state_sha256.copy(record.state_sha256.data(), record.state_sha256.size());

        const auto step_group = create_group(file.get(), "/TimeStepper");
        write_attr(step_group.get(), "Delta_ln_a", stepper.delta_ln_a());
        write_attr(step_group.get(), "Current_a", stepper.current_a());
        write_attr(step_group.get(), "CurrentStep", std::uint64_t{stepper.current_step()});

        const auto particle_group = create_group(file.get(), "/Particles");
        const auto uniform_mass = particles.get_uniform_mass();
        write_attr(particle_group.get(), "NumParticles", record.particle_count);
        write_attr(
            particle_group.get(), "UniformMassFlag", std::int32_t{uniform_mass ? 1 : 0});
        write_attr(particle_group.get(), "UniformMass", uniform_mass.value_or(0.0));

        const auto write_column = [&](const char* name, const auto& values) {
            write_dataset(
                particle_group.get(), name, record.particle_count, 1, values.data());
        };
        write_column("pos_x", particles.get_positions_x());
        write_column("pos_y", particles.get_positions_y());
        write_column("pos_z", particles.get_positions_z());
        write_column("mom_x", particles.get_momenta_x());
        write_column("mom_y", particles.get_momenta_y());
        write_column("mom_z", particles.get_momenta_z());
        write_column("ParticleIDs", particles.get_ids());
        if (!uniform_mass) write_column("masses", particles.get_masses());
        check_hdf5(H5Fflush(file.get(), H5F_SCOPE_GLOBAL), "flush restart file");
    }
    publication.publish();
    return record;
}

core::ParticleStore read_restart_shard(
    const config::SimulationParameters& config,
    const std::filesystem::path& path,
    const RestartShardRecord& expected,
    int rank,
    int ranks,
    time::TimeStepper& stepper) {
    // HDF5 would wait for a writer on a FIFO. The digests below cover the rest.
    if (std::filesystem::exists(path) && !std::filesystem::is_regular_file(path)) {
        throw std::runtime_error(
            "Checkpoint shard " + path.string() + " must be a regular file");
    }
    const auto opened = H5FileHandle::checked(
        H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT),
        "open checkpoint shard " + path.string());
    const hid_t file = opened.get();
    const std::string owner = "Restart";
    require_attr(
        file, schema::ATTR_SOFTWARE_NAME, std::string(schema::VAL_SOFTWARE_NAME), owner);
    require_attr(
        file, schema::ATTR_RESTART_SCHEMA, schema::VAL_RESTART_SCHEMA, owner);
    require_attr(
        file, RESTART_PRODUCT_KIND_ATTRIBUTE, std::string(RESTART_PRODUCT_KIND), owner);

    const std::string& ic_sha256 = config.verified_snapshot_ic_sha256();
    const std::string recorded_ic_sha256 =
        read_string_attr(file, VERIFIED_SNAPSHOT_IC_SHA256, 64, owner);
    if (recorded_ic_sha256 != ic_sha256) {
        throw std::runtime_error(
            "The checkpoint was not made from the initial conditions of this "
            "configuration. SHA-256 of the IC snapshot, empty for generated initial "
            "conditions: \"" + ic_sha256 + "\" here, \"" + recorded_ic_sha256
            + "\" in the checkpoint");
    }
    const std::string dynamics_identity = sha256_text(
        restart_dynamics_descriptor(config, ranks));
    if (read_string_attr(file, RESTART_DYNAMICS_SHA256_ATTRIBUTE, 64, owner)
        != dynamics_identity) {
        std::string message = "Restart dynamics identity mismatch: a setting "
            "that changes the dynamics differs from the run that wrote the checkpoint";
        if (config.softening_kernel() != gravity::SofteningKernel::Plummer
            || config.tree_multipole() != gravity::TreeMultipole::Monopole) {
            message += ". If v0.1.2 wrote it, a TreePM run continues only with "
                "gravity.softening_kernel = \"plummer\" and "
                "gravity.tree_multipole = \"monopole\"";
        }
        throw std::runtime_error(message);
    }
    const std::string state_sha256(
        expected.state_sha256.data(), expected.state_sha256.size());
    if (read_string_attr(file, RESTART_STATE_SHA256_ATTRIBUTE, 64, owner) != state_sha256) {
        throw std::runtime_error(
            "Restart state identity does not match committed manifest");
    }

    const auto step_group = open_group(file, "/TimeStepper", owner);
    require_attr(step_group.get(), "Delta_ln_a", stepper.delta_ln_a(), owner);
    const auto step = read_attr<std::uint64_t>(step_group.get(), "CurrentStep", owner);
    const auto current_a = read_attr<double>(step_group.get(), "Current_a", owner);

    // The manifest gives the count that sizes the arrays.
    const auto particle_group = open_group(file, "/Particles", owner);
    require_attr(particle_group.get(), "NumParticles", expected.particle_count, owner);
    require_attr(
        particle_group.get(), "UniformMassFlag",
        static_cast<std::int32_t>(expected.uniform_mass), owner);
    core::ParticleStore loaded;
    if (expected.uniform_mass != 0) {
        if (H5Lexists(particle_group.get(), "masses", H5P_DEFAULT) != 0) {
            throw std::runtime_error(
                "Restart has a masses dataset although UniformMassFlag is 1");
        }
        loaded.set_uniform_mass(
            read_attr<double>(particle_group.get(), "UniformMass", owner));
    }
    const std::size_t n = expected.particle_count;
    loaded.resize(n);
    const auto read_column = [&](const char* name, auto values) {
        using Value = typename decltype(values)::value_type;
        read_rows(
            open_dataset<Value>(particle_group.get(), name, n, 1, owner),
            name, 0, n, values.data());
    };
    read_column("pos_x", loaded.get_positions_x());
    read_column("pos_y", loaded.get_positions_y());
    read_column("pos_z", loaded.get_positions_z());
    read_column("mom_x", loaded.get_momenta_x());
    read_column("mom_y", loaded.get_momenta_y());
    read_column("mom_z", loaded.get_momenta_z());
    read_column("ParticleIDs", loaded.get_ids());
    if (expected.uniform_mass == 0) read_column("masses", loaded.get_masses());

    stepper.restore_state(static_cast<std::size_t>(step), current_a);
    // Covers the step, the scale factor and every particle array, which the run
    // that wrote them had checked.
    if (sha256_restart_state(rank, ranks, dynamics_identity, stepper, loaded)
        != state_sha256) {
        throw std::runtime_error(
            "Restart state identity does not match decoded payload");
    }
    // v0.1.2 wrote checkpoints with any finite speed.
    core::require_admitted_particles(loaded, config.get_box().L, current_a, "Restart");
    return loaded;
}

} // namespace io
} // namespace hyowon
