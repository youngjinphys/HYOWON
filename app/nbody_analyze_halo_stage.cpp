#include "nbody_analyze_halo_stage.hpp"

#include "nbody_analyze_deblend_stage.hpp"
#include "nbody_analyze_outputs.hpp"
#include "nbody_analyze_pair_link_stage.hpp"
#include "nbody_analyze_parallel.hpp"

#include "hyowon/analysis/halo_derived_properties.hpp"
#include "hyowon/analysis/halo_mass_function.hpp"
#include "hyowon/analysis/halo_shape.hpp"
#include "hyowon/analysis/two_point_correlation.hpp"
#include "hyowon/cosmology/units.hpp"
#include "hyowon/halo/fof_membership.hpp"
#include "hyowon/io/checked_output_file.hpp"
#include "hyowon/io/fof_analysis_catalog.hpp"
#include "hyowon/io/output_schema.hpp"

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace hyowon::app::nbody_analyze {

std::vector<halo::FoFMembership> fof_candidates(
    const analysis::AnalysisRequest& request,
    const io::SnapshotDescriptor& snapshot,
    const core::ParticleStore& particles) {
    const core::Real box_size = snapshot.box_size_Mpc_h;
    return halo::find_fof_memberships(
        particles,
        box_size,
        *request.fof_linking_length_b
            * (box_size / static_cast<core::Real>(snapshot.particles_per_dimension)),
        request.fof_min_particles);
}

std::vector<halo::PairLinkHalo> run_halo_stage(
    const analysis::AnalysisRequest& request,
    const io::SnapshotDescriptor& snapshot,
    const io::RunMetadata& metadata,
    const core::ParticleStore& particles,
    const std::filesystem::path& output_directory) {
    const core::Real box_size = snapshot.box_size_Mpc_h;
    const auto memberships = fof_candidates(request, snapshot, particles);
    std::vector<analysis::HaloDerivedProperties> properties(
        memberships.size());
    parallel_for_indices(
        memberships.size(),
        [&](std::size_t group_index) {
            properties[group_index] =
                analysis::HaloDerivedPropertyAnalyzer::compute(
                    particles,
                    memberships[group_index],
                    box_size,
                    snapshot.scale_factor);
        });

    io::write_fof_analysis_catalog(
        (output_directory / io::schema::FILE_FOF_CANDIDATE_ALL).string(),
        memberships,
        properties,
        particles,
        box_size,
        snapshot.scale_factor,
        snapshot.physics_fingerprint,
        metadata,
        *request.fof_linking_length_b,
        request.fof_min_particles);

    if (request.write_standard_so) {
        run_deblended_host_stage(
            request,
            snapshot,
            particles,
            memberships,
            output_directory);
    }

    if (request.hmf_min_mass.has_value()) {
        std::vector<core::Real> masses;
        masses.reserve(properties.size());
        for (const auto& property : properties) {
            masses.push_back(property.mass);
        }
        const auto hmf = analysis::compute_halo_mass_function(
            masses,
            box_size,
            *request.hmf_min_mass / cosmology::units::MassUnit_in_Msun_per_h,
            *request.hmf_max_mass / cosmology::units::MassUnit_in_Msun_per_h,
            request.hmf_bins);
        write_hmf_csv(
            output_directory / "analysis_fof_candidate_hmf.csv",
            hmf,
            request,
            snapshot);
    }

    if (request.xi_min_radius.has_value()) {
        if (properties.size() < 2) {
            throw std::runtime_error(
                "Requested candidate-center 2PCF requires at least two FoF candidates");
        }
        std::vector<core::Vec3> centers;
        centers.reserve(properties.size());
        for (const auto& property : properties) {
            centers.push_back(property.center_of_mass);
        }
        analysis::TwoPointOptions options;
        options.min_radius = *request.xi_min_radius;
        options.max_radius = *request.xi_max_radius;
        options.num_bins = request.xi_bins;
        options.logarithmic_bins = request.xi_binning == "logarithmic";
        const auto xi = analysis::compute_two_point_correlation(
            centers, box_size, options);
        write_xi_csv(
            output_directory / "analysis_fof_candidate_xi.csv",
            xi,
            request,
            snapshot);
    }

    if (request.write_shapes) {
        const analysis::HaloShapeOptions options =
            requested_shape_options(request);
        std::vector<analysis::HaloShapeResult> shapes(memberships.size());
        parallel_for_indices(
            memberships.size(),
            [&](std::size_t group_index) {
                shapes[group_index] = analysis::HaloShapeAnalyzer::compute(
                    particles,
                    properties[group_index].center_of_mass,
                    box_size,
                    memberships[group_index].particle_indices,
                    options);
            });
        const auto path =
            output_directory / "analysis_fof_candidate_shapes.csv";
        io::CheckedOutputFile output(path, "halo analysis product");
        output << "# product_kind=analysis_fof_candidate_shapes\n";
        write_single_snapshot_csv_metadata(
            output, request.snapshot_path, snapshot);
        output << "# object_kind=fof_candidate\n"
               << "# selection=periodic_friends_of_friends\n"
               << "# fof_linking_length_b="
               << *request.fof_linking_length_b << '\n'
               << "# fof_min_particles=" << request.fof_min_particles << '\n'
               << "# estimator=fixed_fof_membership_shape_tensor\n"
               << "# center=fof_candidate_periodic_intrinsic_mass_weighted_com\n"
               << "# aperture=fixed_fof_candidate_all_membership\n"
               << "# membership_reselection=false\n"
               << "# substructure_removal=false\n";
        write_shape_tensor_csv_metadata(output, "", options);
        output
               << "# shape_availability=computed_flag\n"
               << "# triaxiality_definition=(lambda_a-lambda_b)/(lambda_a-lambda_c)\n"
               << "# triaxiality_availability=triaxiality_defined_flag\n"
               << "# unavailable_numeric_fields=zero_placeholders\n"
               << "id,num_particles,directional_particle_count,shape_status,computed,b_over_a,c_over_a,"
                  "triaxiality,triaxiality_defined,converged,iterations,"
                  "use_reduced_tensor\n";
        for (std::size_t group_index = 0;
             group_index < memberships.size();
             ++group_index) {
            const auto& shape = shapes[group_index];
            output << memberships[group_index].id << ','
                   << shape.particle_count << ','
                   << shape.directional_particle_count << ','
                   << shape.status << ','
                   << (shape.computed() ? 1 : 0) << ','
                   << shape.axis_ratio_b_over_a << ','
                   << shape.axis_ratio_c_over_a << ',' << shape.triaxiality
                   << ',' << (shape.triaxiality_defined() ? 1 : 0)
                   << ',' << (shape.converged ? 1 : 0) << ','
                   << shape.iterations << ','
                   << (options.use_reduced_tensor ? 1 : 0) << '\n';
        }
        output.publish();
    }

    if (request.progenitor_snapshot.empty()) return {};
    return pair_link_halos(memberships, particles);
}

} // namespace hyowon::app::nbody_analyze
