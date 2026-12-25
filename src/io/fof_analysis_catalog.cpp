#include "hyowon/io/fof_analysis_catalog.hpp"

#include "hyowon/io/durable_publication.hpp"
#include "hyowon/io/hdf5_objects.hpp"
#include "hyowon/io/output_schema.hpp"

#include <hdf5.h>

#include <cstdint>
#include <initializer_list>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace hyowon::io {
void write_fof_analysis_catalog(
    const std::string& filename,
    std::span<const halo::FoFMembership> memberships,
    std::span<const analysis::HaloDerivedProperties> properties,
    const core::ParticleStore& particles,
    core::Real box_size,
    core::Real scale_factor,
    const std::string& physics_fingerprint,
    const RunMetadata& metadata,
    core::Real linking_length_b,
    std::uint64_t min_particles) {
    using Property = analysis::HaloDerivedProperties;
    const std::string lineage = "derived_analysis";
    const std::string metadata_json = metadata.to_json();
    const auto particle_ids = particles.get_ids();

    std::vector<std::uint64_t> group_offsets{0};
    group_offsets.reserve(memberships.size() + 1);
    std::vector<std::uint64_t> member_ids;
    for (const auto& membership : memberships) {
        for (const std::size_t particle_index : membership.particle_indices) {
            member_ids.push_back(particle_ids[particle_index]);
        }
        group_offsets.push_back(member_ids.size());
    }

    DurablePublication publication(
        filename,
        "split FoF analysis catalog");
    {
        auto file = create_hdf5_file(
            publication.staging_path(), "create split FoF analysis catalog");
        const auto dense_attributes = provenance_group_creation_properties();
        const auto membership_group = create_group(
            file.get(), schema::GROUP_FOF_MEMBERSHIP, dense_attributes);
        const auto property_group = create_group(
            file.get(), schema::GROUP_HALO_DERIVED_PROPERTIES, dense_attributes);

        const auto write_common_binding = [&](
            hid_t group,
            const std::string& tracer_species,
            const std::string& selection_function,
            const std::string& normalization_convention) {
            write_attr(group, schema::ATTR_PRODUCT_LINEAGE, lineage);
            write_attr(group, schema::ATTR_PHYSICS_FINGERPRINT, physics_fingerprint);
            write_attr(group, schema::ATTR_RUN_METADATA_JSON, metadata_json);
            write_attr(group, schema::ATTR_CATALOG_BOX_SIZE, box_size);
            write_attr(group, schema::ATTR_SCALE_FACTOR, scale_factor);
            write_attr(group, schema::ATTR_TRACER_SPECIES, tracer_species);
            write_attr(group, schema::ATTR_SELECTION_FUNCTION, selection_function);
            write_attr(
                group, schema::ATTR_COORDINATE_FRAME,
                schema::VAL_CATALOG_COORDINATE_FRAME);
            write_attr(
                group, schema::ATTR_PERIODIC_BOUNDARY_CONVENTION,
                schema::VAL_CATALOG_PERIODIC_BOUNDARY_CONVENTION);
            write_attr(
                group, schema::ATTR_EPOCH_CONVENTION,
                schema::VAL_CATALOG_EPOCH_CONVENTION);
            write_attr(
                group, schema::ATTR_PHASE_SPACE_GAUGE,
                schema::VAL_CATALOG_PHASE_SPACE_GAUGE);
            write_attr(
                group, schema::ATTR_NORMALIZATION_CONVENTION, normalization_convention);
            write_attr(
                group, schema::ATTR_WEIGHTING_CONVENTION,
                schema::VAL_CATALOG_WEIGHTING_CONVENTION);
        };
        write_attr(
            membership_group.get(), schema::ATTR_LINKING_LENGTH_B, linking_length_b);
        write_attr(
            membership_group.get(), schema::ATTR_MIN_PARTICLES, min_particles);
        write_common_binding(
            membership_group.get(),
            schema::VAL_FOF_MEMBERSHIP_TRACER_SPECIES,
            schema::VAL_FOF_MEMBERSHIP_SELECTION_FUNCTION,
            schema::VAL_FOF_MEMBERSHIP_NORMALIZATION_CONVENTION);
        write_attr(
            property_group.get(), schema::ATTR_MEMBERSHIP_GROUP_PATH,
            schema::GROUP_FOF_MEMBERSHIP);
        write_attr(
            property_group.get(), schema::ATTR_MASS_DEFINITION,
            schema::VAL_FOF_MASS_DEFINITION);
        write_common_binding(
            property_group.get(),
            schema::VAL_HALO_DERIVED_TRACER_SPECIES,
            schema::VAL_HALO_DERIVED_SELECTION_FUNCTION,
            schema::VAL_HALO_DERIVED_NORMALIZATION_CONVENTION);

        // One row per halo, from a member of its properties.
        const auto count_column = [&](
            hid_t group, const std::string& name, std::size_t Property::* member,
            const std::string& unit) {
            std::vector<std::uint64_t> column;
            column.reserve(properties.size());
            for (const auto& property : properties) column.push_back(property.*member);
            write_dataset(
                group, name, column.size(), 1, column.data(), {{schema::ATTR_UNIT, unit}});
        };
        const auto real_column = [&](
            const std::string& name, core::Real Property::* member,
            const std::string& unit) {
            std::vector<core::Real> column;
            column.reserve(properties.size());
            for (const auto& property : properties) column.push_back(property.*member);
            write_dataset(
                property_group.get(), name, column.size(), 1, column.data(),
                {{schema::ATTR_UNIT, unit}});
        };
        const auto vector_column = [&](
            const std::string& name, core::Vec3 Property::* member,
            std::initializer_list<std::pair<std::string, std::string>> attributes) {
            std::vector<core::Real> column;
            column.reserve(3 * properties.size());
            for (const auto& property : properties) {
                const core::Vec3& value = property.*member;
                column.insert(column.end(), {value.x, value.y, value.z});
            }
            write_dataset(
                property_group.get(), name, properties.size(), 3, column.data(), attributes);
        };

        count_column(
            membership_group.get(), schema::DATASET_MEMBERSHIP_GROUP_IDS,
            &Property::halo_id, schema::UNIT_DIMENSIONLESS);
        count_column(
            membership_group.get(), schema::DATASET_MEMBERSHIP_GROUP_SIZES,
            &Property::particle_count, schema::UNIT_PARTICLES);
        write_dataset(
            membership_group.get(), schema::DATASET_MEMBERSHIP_GROUP_OFFSETS,
            group_offsets.size(), 1, group_offsets.data(),
            {{schema::ATTR_UNIT, schema::UNIT_PARTICLES}});
        write_dataset(
            membership_group.get(), schema::DATASET_MEMBERSHIP_PARTICLE_IDS,
            member_ids.size(), 1, member_ids.data(),
            {{schema::ATTR_UNIT, schema::UNIT_DIMENSIONLESS}});

        count_column(
            property_group.get(), schema::DATASET_DERIVED_HALO_IDS,
            &Property::halo_id, schema::UNIT_DIMENSIONLESS);
        count_column(
            property_group.get(), schema::DATASET_DERIVED_PARTICLE_COUNTS,
            &Property::particle_count, schema::UNIT_PARTICLES);
        real_column(
            schema::DATASET_DERIVED_MASSES, &Property::mass, schema::UNIT_CODE_MASS);
        vector_column(
            schema::DATASET_DERIVED_CENTERS, &Property::center_of_mass,
            {{schema::ATTR_UNIT, schema::UNIT_COMOVING_MPC_PER_H}});
        vector_column(
            schema::DATASET_DERIVED_MEAN_MOMENTA, &Property::mean_momentum,
            {{schema::ATTR_UNIT, schema::UNIT_CANONICAL_MOMENTUM},
             {schema::ATTR_MOMENTUM_CONVENTION, schema::VAL_MOMENTUM_CONVENTION}});
        vector_column(
            schema::DATASET_DERIVED_MEAN_VELOCITIES, &Property::mean_velocity,
            {{schema::ATTR_UNIT, schema::UNIT_PECULIAR_VELOCITY},
             {schema::ATTR_VELOCITY_CONVENTION, schema::VAL_FOF_VELOCITY_CONVENTION}});
        vector_column(
            schema::DATASET_DERIVED_VELOCITY_DISPERSIONS, &Property::velocity_dispersion,
            {{schema::ATTR_UNIT, schema::UNIT_PECULIAR_VELOCITY}});
        real_column(
            schema::DATASET_DERIVED_VELOCITY_DISPERSION_3D,
            &Property::velocity_dispersion_3d, schema::UNIT_PECULIAR_VELOCITY);
        vector_column(
            schema::DATASET_DERIVED_ANGULAR_MOMENTA_COMOVING,
            &Property::angular_momentum_comoving,
            {{schema::ATTR_UNIT, schema::UNIT_COMOVING_ANGULAR_MOMENTUM},
             {"AngularMomentumConvention", schema::VAL_ANGULAR_MOMENTUM_CONVENTION}});
        vector_column(
            schema::DATASET_DERIVED_SPECIFIC_ANGULAR_MOMENTA_COMOVING,
            &Property::specific_angular_momentum_comoving,
            {{schema::ATTR_UNIT, schema::UNIT_SPECIFIC_COMOVING_ANGULAR_MOMENTUM},
             {"AngularMomentumConvention", schema::VAL_ANGULAR_MOMENTUM_CONVENTION}});
        real_column(
            schema::DATASET_DERIVED_RMS_RADII_COMOVING, &Property::rms_radius_comoving,
            schema::UNIT_COMOVING_MPC_PER_H);
        real_column(
            schema::DATASET_DERIVED_MAX_RADII_COMOVING, &Property::max_radius_comoving,
            schema::UNIT_COMOVING_MPC_PER_H);

        check_hdf5(
            H5Fflush(file.get(), H5F_SCOPE_GLOBAL),
            "flush split FoF analysis catalog");
    }
    publication.publish();
}

} // namespace hyowon::io
