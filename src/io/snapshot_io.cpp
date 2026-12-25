#include "hyowon/io/snapshot_io.hpp"

#include "hyowon/core/particle_admission.hpp"
#include "hyowon/cosmology/units.hpp"
#include "hyowon/io/content_hash.hpp"
#include "hyowon/io/output_schema.hpp"
#include "hyowon/io/snapshot_descriptor.hpp"
#include "hyowon/io/snapshot_physics.hpp"
#include "snapshot_hdf5.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace hyowon::io {
namespace detail {

ParticleRows::ParticleRows(std::size_t capacity, bool explicit_masses)
    : coordinates(3 * capacity),
      velocities(3 * capacity),
      ids(capacity),
      masses(explicit_masses ? capacity : 0) {}

void ParticleRows::pack(
    const core::ParticleStore& particles, core::Real current_a,
    std::size_t begin, std::size_t count) {
    const std::array position{
        particles.get_positions_x(), particles.get_positions_y(), particles.get_positions_z()};
    const std::array momentum{
        particles.get_momenta_x(), particles.get_momenta_y(), particles.get_momenta_z()};
    const core::Real inv_a = 1.0 / current_a;
    for (std::size_t row = 0; row < count; ++row) {
        for (std::size_t axis = 0; axis < 3; ++axis) {
            coordinates[3 * row + axis] = position[axis][begin + row];
            velocities[3 * row + axis] = momentum[axis][begin + row] * inv_a;
        }
    }
    std::copy_n(particles.get_ids().begin() + begin, count, ids.begin());
    if (!masses.empty()) {
        std::copy_n(particles.get_masses().begin() + begin, count, masses.begin());
    }
}

SnapshotFile::SnapshotFile(
    const std::filesystem::path& path,
    const config::SimulationParameters& config,
    const RunMetadata& run,
    core::Real current_a,
    core::Real uniform_mass)
    : file_(create_hdf5_file(path, "create snapshot " + path.string())) {
    const auto& box = config.get_box();
    const auto& cosmology = config.get_cosmology();
    const SnapshotGenerationProvenance& generation = run.generation;
    {
        const auto group = create_group(file_.get(), schema::GROUP_HEADER);
        const hid_t header = group.get();
        // The configuration bounds N^3 by the uint32 range.
        const std::array<std::uint32_t, 6> counts{
            0, static_cast<std::uint32_t>(config.num_particles())};
        write_attr(header, schema::ATTR_NUM_PART_THIS_FILE, counts);
        write_attr(header, schema::ATTR_NUM_PART_TOTAL, counts);
        write_attr(header, schema::ATTR_MASS_TABLE, std::array<double, 6>{0.0, uniform_mass});
        write_attr(header, schema::ATTR_TIME, current_a);
        write_attr(header, schema::ATTR_REDSHIFT, 1.0 / current_a - 1.0);
        write_attr(header, schema::ATTR_BOX_SIZE, box.L);
        write_attr(header, schema::ATTR_OMEGA0, cosmology.omega_m);
        write_attr(header, schema::ATTR_OMEGA_LAMBDA, cosmology.omega_lambda);
        write_attr(header, schema::ATTR_HUBBLE_PARAM, cosmology.h);
        write_attr(header, schema::ATTR_NUM_FILES, std::int32_t{1});
        write_attr(header, schema::ATTR_FLAG_DOUBLE_PRECISION, std::int32_t{1});
        write_attr(header, schema::ATTR_UNIT_LENGTH_IN_CM, cosmology::units::UnitLength_in_cm);
        write_attr(header, schema::ATTR_UNIT_MASS_IN_G, cosmology::units::UnitMass_in_g);
        write_attr(
            header, schema::ATTR_UNIT_VELOCITY_IN_CM_PER_S,
            cosmology::units::UnitVelocity_in_cm_s);
    }
    {
        const auto group = create_group(file_.get(), schema::GROUP_PARAMETERS);
        const hid_t parameters = group.get();
        write_attr(parameters, schema::ATTR_SEED, generation.seed);
        write_attr(parameters, schema::ATTR_PARTICLES_PER_DIM, static_cast<std::uint32_t>(box.N));
        write_attr(parameters, schema::ATTR_PM_MESH_PER_DIM, static_cast<std::uint32_t>(box.N_mesh));
        write_attr(
            parameters, schema::ATTR_IC_MESH_PER_DIM,
            static_cast<std::uint32_t>(generation.ic_mesh_per_dimension));
        write_attr(parameters, schema::ATTR_IC_AMPLITUDE_MODE, generation.ic_amplitude_mode);
        write_attr(parameters, schema::ATTR_IC_PHASE_PAIRING, generation.ic_phase_pairing);
        write_attr(parameters, schema::ATTR_SOFTENING_COMOVING, config.eps());
        write_attr(parameters, schema::ATTR_SIGMA8, cosmology.sigma8);
        write_attr(parameters, schema::ATTR_N_S, cosmology.n_s);
        write_attr(parameters, schema::ATTR_OMEGA_B, cosmology.omega_b);
        write_attr(parameters, schema::ATTR_LPT_ORDER, std::int32_t{generation.lpt_order});
        write_attr(
            parameters, schema::ATTR_POWER_SPECTRUM_FIDELITY, generation.power_spectrum_fidelity);
    }
    {
        const auto group = create_group(
            file_.get(), schema::GROUP_CONFIG, provenance_group_creation_properties());
        const hid_t recorded = group.get();
        write_attr(recorded, schema::ATTR_SOFTWARE_NAME, std::string(schema::VAL_SOFTWARE_NAME));
        write_attr(recorded, schema::ATTR_SNAPSHOT_SCHEMA, std::string(schema::VAL_SNAPSHOT_SCHEMA));
        write_attr(
            recorded, schema::ATTR_PHYSICS_FINGERPRINT, snapshot_physics_fingerprint(config));
        write_attr(recorded, schema::ATTR_RUN_METADATA_JSON, run.to_json());
        for (const auto& binding : schema::NATIVE_SNAPSHOT_SEMANTIC_BINDINGS) {
            write_attr(recorded, std::string(binding.attribute), std::string(binding.value));
        }
    }
    const auto group = create_group(file_.get(), schema::GROUP_PART_TYPE_1);
    const hsize_t rows = config.num_particles();
    coordinates_ = create_dataset<double>(
        group.get(), schema::DATASET_COORDINATES, rows, 3,
        {{schema::ATTR_UNIT, schema::VAL_COORDINATE_DATASET_UNIT}});
    velocities_ = create_dataset<double>(
        group.get(), schema::DATASET_VELOCITIES, rows, 3,
        {{schema::ATTR_UNIT, schema::VAL_VELOCITY_DATASET_UNIT},
         {schema::ATTR_VELOCITY_CONVENTION, schema::VAL_VELOCITY_CONVENTION}});
    ids_ = create_dataset<std::uint64_t>(
        group.get(), schema::DATASET_PARTICLE_IDS, rows, 1,
        {{schema::ATTR_UNIT, schema::VAL_PARTICLE_ID_DATASET_UNIT}});
    if (uniform_mass == 0.0) {
        masses_ = create_dataset<double>(
            group.get(), schema::DATASET_MASSES, rows, 1,
            {{schema::ATTR_UNIT, schema::VAL_MASS_DATASET_UNIT}});
    }
}

void SnapshotFile::write(
    const ParticleRows& rows, std::size_t offset, std::size_t count) {
    write_rows(coordinates_, schema::DATASET_COORDINATES, offset, count, rows.coordinates.data());
    write_rows(velocities_, schema::DATASET_VELOCITIES, offset, count, rows.velocities.data());
    write_rows(ids_, schema::DATASET_PARTICLE_IDS, offset, count, rows.ids.data());
    if (!rows.masses.empty()) {
        write_rows(masses_, schema::DATASET_MASSES, offset, count, rows.masses.data());
    }
}

void SnapshotFile::flush() {
    check_hdf5(H5Fflush(file_.get(), H5F_SCOPE_GLOBAL), "flush snapshot file");
}

} // namespace detail

namespace {

// Rows per hyperslab read: bounds the I/O buffer and does not change any value.
constexpr std::size_t SNAPSHOT_READ_BATCH_PARTICLES = std::size_t{1} << 20;

// Opens a particle dataset and checks its storage, shape, type and unit.
//
// Native snapshots store every particle array in the file itself, contiguous,
// uncompressed and fully written. Readers open and check each dataset before
// allocating arrays sized by its extent, so the allocation is bounded by bytes
// the file actually holds: a small file cannot declare a large population
// through unallocated, sparse or filtered (compressed) storage.
template <typename T>
H5DatasetHandle open_snapshot_dataset(
    hid_t group,
    const std::string& name,
    hsize_t rows,
    hsize_t columns,
    const std::string& unit) {
    auto dataset = open_dataset<T>(group, name, rows, columns, "Snapshot");
    const auto creation = H5PropertyHandle::checked(
        H5Dget_create_plist(dataset.get()), "creation properties of dataset " + name);
    if (H5Pget_layout(creation.get()) != H5D_CONTIGUOUS) {
        throw std::runtime_error(
            "Native snapshot dataset must use contiguous storage: " + name
            + ". A copy that was chunked or compressed after HYOWON wrote it "
              "must be rewritten with contiguous, unfiltered datasets before "
              "it is read");
    }
    // HDF5 1.10 reports the stored size from the header without comparing it
    // with the file.
    const auto file = H5FileHandle::checked(
        H5Iget_file_id(dataset.get()), "file of dataset " + name);
    hsize_t file_size = 0;
    check_hdf5(H5Fget_filesize(file.get(), &file_size), "query the snapshot file size");
    const haddr_t begin = H5Dget_offset(dataset.get());
    const hsize_t stored = H5Dget_storage_size(dataset.get());
    if (stored < rows * columns * sizeof(T) || begin == HADDR_UNDEF
        || begin > file_size || stored > file_size - begin) {
        throw std::runtime_error("Snapshot dataset " + name + " is not fully written");
    }
    require_attr(dataset.get(), schema::ATTR_UNIT, unit, "Snapshot dataset " + name);
    return dataset;
}

// Strictly increasing IDs need no workspace, IDs that are all below the count use
// a bitmap of one bit each, and other layouts one sorted copy.
void require_unique_ids(std::span<const core::ParticleId> ids) {
    if (std::adjacent_find(ids.begin(), ids.end(), std::greater_equal<>{}) == ids.end()) return;

    const std::uint64_t n = ids.size();
    bool duplicate = false;
    if (std::all_of(ids.begin(), ids.end(), [n](core::ParticleId id) { return id < n; })) {
        std::vector<std::uint64_t> seen(n / 64 + 1);
        for (const core::ParticleId id : ids) {
            const std::uint64_t mask = std::uint64_t{1} << (id % 64);
            duplicate |= (seen[id / 64] & mask) != 0;
            seen[id / 64] |= mask;
        }
    } else {
        std::vector<core::ParticleId> sorted(ids.begin(), ids.end());
        std::sort(sorted.begin(), sorted.end());
        duplicate = std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end();
    }
    if (duplicate) {
        throw std::invalid_argument("Snapshot contains duplicate stable ParticleIDs");
    }
}

} // namespace

core::ParticleStore read_snapshot_particles(
    hid_t file,
    const SnapshotDescriptor& descriptor,
    core::Real box_size,
    std::size_t offset,
    std::size_t count) {
    const std::size_t total = descriptor.particle_count;
    const auto group = open_group(file, schema::GROUP_PART_TYPE_1);
    const auto coordinates = open_snapshot_dataset<double>(
        group.get(), schema::DATASET_COORDINATES, total, 3,
        schema::VAL_COORDINATE_DATASET_UNIT);
    const auto velocities = open_snapshot_dataset<double>(
        group.get(), schema::DATASET_VELOCITIES, total, 3,
        schema::VAL_VELOCITY_DATASET_UNIT);
    require_attr(
        velocities.get(), schema::ATTR_VELOCITY_CONVENTION,
        schema::VAL_VELOCITY_CONVENTION, "Snapshot dataset " + schema::DATASET_VELOCITIES);
    const auto ids = open_snapshot_dataset<std::uint64_t>(
        group.get(), schema::DATASET_PARTICLE_IDS, total, 1,
        schema::VAL_PARTICLE_ID_DATASET_UNIT);
    const htri_t has_masses = H5Lexists(
        group.get(), schema::DATASET_MASSES.c_str(), H5P_DEFAULT);
    if (has_masses < 0 || (has_masses > 0) == descriptor.uniform_mass()) {
        throw std::runtime_error(
            "Snapshot must give the particle masses in exactly one of MassTable and Masses");
    }
    H5DatasetHandle masses;
    if (!descriptor.uniform_mass()) {
        masses = open_snapshot_dataset<double>(
            group.get(), schema::DATASET_MASSES, total, 1,
            schema::VAL_MASS_DATASET_UNIT);
    }

    core::ParticleStore particles;
    if (descriptor.uniform_mass()) particles.set_uniform_mass(descriptor.uniform_particle_mass);
    particles.resize(count);

    const std::size_t batch = std::min(count, SNAPSHOT_READ_BATCH_PARTICLES);
    const auto read_vectors = [&](
        const H5DatasetHandle& dataset,
        const std::string& name,
        const std::array<std::span<core::Real>, 3>& columns,
        core::Real factor) {
        std::vector<core::Real> rows(3 * batch);
        for (std::size_t begin = 0; begin < count; begin += batch) {
            const std::size_t size = std::min(batch, count - begin);
            read_rows(dataset, name, offset + begin, size, rows.data());
            for (std::size_t row = 0; row < size; ++row) {
                for (std::size_t axis = 0; axis < 3; ++axis) {
                    columns[axis][begin + row] = factor * rows[3 * row + axis];
                }
            }
        }
    };
    read_vectors(
        coordinates, schema::DATASET_COORDINATES,
        {particles.get_positions_x(), particles.get_positions_y(), particles.get_positions_z()},
        1.0);
    // p = a v
    read_vectors(
        velocities, schema::DATASET_VELOCITIES,
        {particles.get_momenta_x(), particles.get_momenta_y(), particles.get_momenta_z()},
        descriptor.scale_factor);
    read_rows(
        ids, schema::DATASET_PARTICLE_IDS, offset, count, particles.get_ids().data());
    if (!descriptor.uniform_mass()) {
        read_rows(
            masses, schema::DATASET_MASSES, offset, count, particles.get_masses().data());
    }
    core::require_admitted_particles(particles, box_size, descriptor.scale_factor, "Snapshot");
    require_unique_ids(particles.get_ids());
    return particles;
}

void write_snapshot(
    const config::SimulationParameters& config,
    const core::ParticleStore& particles,
    core::Real current_a,
    const std::filesystem::path& path,
    ExistingOutput existing,
    std::string* published_object_sha256_out,
    const std::optional<std::string>& restart_parent) {
    if (particles.num_owned_particles() != config.num_particles()) {
        throw std::invalid_argument(
            "Snapshot owned-particle count disagrees with configured N^3");
    }
    DurablePublication publication(path, "native snapshot publication", existing);
    {
        const auto uniform_mass = particles.get_uniform_mass();
        detail::SnapshotFile file(
            publication.staging_path(), config,
            RunMetadata::from_config(config, true, restart_parent),
            current_a, uniform_mass.value_or(0.0));
        const std::size_t total = particles.num_owned_particles();
        const std::size_t batch = std::min(total, detail::snapshot_batch(config));
        detail::ParticleRows rows(batch, !uniform_mass);
        for (std::size_t offset = 0; offset < total; offset += batch) {
            const std::size_t count = std::min(batch, total - offset);
            rows.pack(particles, current_a, offset, count);
            file.write(rows, offset, count);
        }
        file.flush();
    }
    std::string sha256;
    if (published_object_sha256_out != nullptr) {
        sha256 = sha256_file(publication.staging_path(), "Snapshot");
    }
    publication.publish();
    if (published_object_sha256_out != nullptr) {
        *published_object_sha256_out = std::move(sha256);
    }
}

} // namespace hyowon::io
