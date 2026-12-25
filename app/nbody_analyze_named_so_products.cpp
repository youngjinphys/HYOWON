#include "nbody_analyze_named_so_products.hpp"
#include "nbody_analyze_outputs.hpp"

#include "hyowon/analysis/halo_shape.hpp"
#include "hyowon/analysis/halo_spin.hpp"
#include "hyowon/analysis/halo_vmax.hpp"
#include "hyowon/halo/density_peak_deblender.hpp"
#include "hyowon/halo/periodic_neighbor_index.hpp"
#include "hyowon/io/checked_output_file.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <ostream>
#include <string_view>

namespace hyowon::app::nbody_analyze {
namespace {

void write_so_seed_csv_metadata(
    std::ostream& output,
    std::string_view unresolved_numeric_fields,
    const std::vector<halo::StandardSOSeedEvaluation>& evaluations,
    const analysis::AnalysisRequest& request,
    const io::SnapshotDescriptor& snapshot) {
    std::size_t unresolved_count = 0;
    for (const auto& evaluation : evaluations) {
        for (const auto& measurement : evaluation.measurements) {
            if (!measurement.crossing) ++unresolved_count;
        }
    }
    write_single_snapshot_csv_metadata(
        output, request.snapshot_path, snapshot);
    output
        << "# object_kind=density_peak_centered_standard_spherical_overdensity\n"
        << "# seed_selection=fof_candidates_then_fixed_k_density_peak_deblend_retained_host_minimum_then_named_so\n"
        << "# catalog_semantics=independent_seeded_so_measurements_not_distinct_host_catalog\n"
        << "# host_subhalo_classification=not_performed\n"
        << "# overlapping_so_apertures=allowed\n"
        << "# gravitational_unbinding=not_performed\n"
        << "# so_maximum_periodic_aperture=box_size_over_2\n"
        << "# crossing_unresolved_count=" << unresolved_count << '\n'
        << "# crossing_unresolved_reason=not_recorded_may_include_periodic_aperture_limit\n"
        << "# crossing_unresolved_numeric_fields="
        << unresolved_numeric_fields << '\n'
        << "# so_crossing_policy=first_outward_mean_enclosed_density_crossing\n"
        << "# fof_linking_length_b=" << *request.fof_linking_length_b << '\n'
        << "# fof_min_particles=" << request.fof_min_particles << '\n'
        << "# peak_density_k_neighbors="
        << request.peak_density_k_neighbors << '\n'
        << "# deblended_min_particles="
        << request.deblended_min_particles << '\n'
        << "# peak_saddle_merge_ratio="
        << *request.peak_saddle_merge_ratio << '\n'
        << "# saddle_merge_rule=" << halo::peak_saddle_merge_rule << '\n'
        << "# radius_unit=comoving_Mpc_per_h\n"
        << "# mass_unit=1e10_Msun_per_h\n"
        << "# reference_density_unit=1e10_Msun_per_h_per_(Mpc_per_h)^3_comoving\n";
}

// The columns that identify one row of either product.
void write_so_row_key(
    std::ostream& output,
    const halo::NamedSOSeed& seed,
    std::size_t definition) {
    output << seed.candidate_id << ',' << seed.deblended_seed_id << ','
           << seed.peak_particle_id << ','
           << halo::standard_so_mass_requests[definition].name
           << ",density_peak_particle,";
}

} // namespace

void write_standard_so_csv(
    const std::filesystem::path& path,
    const std::vector<halo::StandardSOSeedEvaluation>& evaluations,
    const analysis::AnalysisRequest& request,
    const io::SnapshotDescriptor& snapshot) {
    io::CheckedOutputFile output(path, "deblended host analysis product");
    output << "# product_kind=analysis_standard_so\n";
    write_so_seed_csv_metadata(
        output,
        "radius_mass_geometric_particle_count_zero_placeholders",
        evaluations,
        request,
        snapshot);
    output
        << "# definitions=M200m,M200c,Mvir_BN98\n"
        << "# membership=geometric_so_all_when_crossing_resolved\n"
        << "# membership_product=analysis_halo_membership_views.hdf5\n"
        << "# membership_query=exact_periodic_index_squared_distance_filter\n"
        << "candidate_id,deblended_seed_id,peak_particle_id,mass_definition,"
           "center_kind,scale_factor,reference_density_kind,"
           "reference_density,overdensity_threshold,radius,mass,"
           "geometric_particle_count,crossing_resolved\n";
    for (const auto& evaluation : evaluations) {
        for (std::size_t definition = 0;
             definition < evaluation.measurements.size();
             ++definition) {
            const auto& measurement = evaluation.measurements[definition];
            const auto crossing =
                measurement.crossing.value_or(halo::SOCrossing{});
            write_so_row_key(output, evaluation.seed, definition);
            output << snapshot.scale_factor << ','
                   << halo::so_reference_density_name(
                          halo::standard_so_mass_requests[definition]
                              .reference_density_kind)
                   << ',' << measurement.reference_density << ','
                   << measurement.overdensity_threshold << ','
                   << crossing.radius << ',' << crossing.mass << ','
                   << crossing.particle_count << ','
                   << (measurement.crossing ? 1 : 0) << '\n';
        }
    }
    output.publish();
}

void write_standard_so_derived_products(
    const std::filesystem::path& path,
    const core::ParticleStore& particles,
    analysis::HaloMembershipCatalogWriter& membership_output,
    const std::vector<halo::StandardSOSeedEvaluation>& evaluations,
    const analysis::AnalysisRequest& request,
    const io::SnapshotDescriptor& snapshot) {
    const core::Real box_size = snapshot.box_size_Mpc_h;
    const analysis::HaloShapeOptions shape_options =
        requested_shape_options(request);

    io::CheckedOutputFile output(path, "named SO derived analysis product");
    output << "# product_kind=analysis_standard_so_derived\n";
    write_so_seed_csv_metadata(
        output,
        "aperture_and_derived_values_zero_placeholders",
        evaluations,
        request,
        snapshot);
    output
        << "# center=density_peak_particle\n"
        << "# membership=geometric_so_all\n"
        << "# membership_product=analysis_halo_membership_views.hdf5\n"
        << "# aperture=named_so_radius\n"
        << "# aperture_query=exact_periodic_index_squared_distance_filter\n"
        << "# vmax_radius=physical_a_times_comoving_radius\n"
        << "# vmax_model=unsoftened_discrete_enclosed_mass_no_positive_radius_floor\n"
        << "# vmax_reported_radius=comoving_Mpc_h\n"
        << "# spin_definition=bullock_2001_exact_geometric_so_membership\n"
        << "# shape_tensor=fixed_spherical_membership_shape_tensor\n";
    write_shape_tensor_csv_metadata(output, "shape_", shape_options);
    output
        << "# shape_ellipsoidal_reselection=false\n"
        << "# shape_availability=shape_computed_flag\n"
        << "# triaxiality_definition=(lambda_a-lambda_b)/(lambda_a-lambda_c)\n"
        << "# triaxiality_availability=triaxiality_defined_flag\n"
        << "# shape_unavailable_numeric_fields=zero_placeholders\n"
        << "candidate_id,deblended_seed_id,peak_particle_id,mass_definition,"
           "center_kind,membership_view,aperture_radius_comoving,"
           "aperture_mass,particle_count,crossing_resolved,spin_status,"
           "spin_computed,bullock_lambda,vmax_computed,vmax_km_s,"
           "r_vmax_comoving_Mpc_h,shape_status,shape_directional_particle_count,"
           "shape_computed,shape_converged,"
           "shape_iterations,b_over_a,c_over_a,triaxiality,"
           "triaxiality_defined\n";

    std::optional<halo::PeriodicNeighborIndex> index;
    if (!evaluations.empty()) index.emplace(particles, box_size);
    std::vector<std::size_t> members;
    std::vector<core::ParticleId> member_ids;
    for (const auto& evaluation : evaluations) {
        const auto& seed = evaluation.seed;
        for (std::size_t definition = 0;
             definition < evaluation.measurements.size();
             ++definition) {
            const auto& measurement = evaluation.measurements[definition];
            const auto crossing =
                measurement.crossing.value_or(halo::SOCrossing{});
            write_so_row_key(output, seed, definition);
            output << "geometric_so_all," << crossing.radius << ','
                   << crossing.mass << ',' << crossing.particle_count << ','
                   << (measurement.crossing ? 1 : 0) << ',';

            members.clear();
            member_ids.clear();
            analysis::VmaxResult vmax;
            analysis::SpinResult spin{"crossing_unresolved"};
            analysis::HaloShapeResult shape;
            shape.status = "crossing_unresolved";
            if (measurement.crossing) {
                index->collect_within(seed.center, crossing.radius, members);
                // In order of particle ID, so that neither the catalog nor the
                // sums below depend on the order of the snapshot.
                const auto ids = particles.get_ids();
                std::sort(
                    members.begin(),
                    members.end(),
                    [&](std::size_t lhs, std::size_t rhs) {
                        return ids[lhs] < ids[rhs];
                    });
                for (const std::size_t member : members) {
                    member_ids.push_back(ids[member]);
                }

                vmax = analysis::compute_vmax(
                    particles,
                    seed.center,
                    box_size,
                    members,
                    snapshot.scale_factor);
                spin = analysis::compute_spin(
                    particles,
                    seed.center,
                    crossing.radius,
                    crossing.mass,
                    box_size,
                    snapshot.scale_factor,
                    members);
                shape = analysis::HaloShapeAnalyzer::compute(
                    particles,
                    seed.center,
                    box_size,
                    members,
                    shape_options);
            }
            membership_output.append_geometric_so(
                seed.candidate_id,
                seed.deblended_seed_id,
                seed.peak_particle_id,
                definition,
                member_ids);

            output << spin.status << ',' << (spin.computed() ? 1 : 0) << ','
                   << spin.bullock_lambda << ','
                   << (vmax.computed ? 1 : 0) << ',' << vmax.vmax_km_s << ','
                   << vmax.r_vmax_comoving_Mpc_h << ','
                   << shape.status << ','
                   << shape.directional_particle_count << ','
                   << (shape.computed() ? 1 : 0) << ','
                   << (shape.converged ? 1 : 0) << ','
                   << shape.iterations << ','
                   << shape.axis_ratio_b_over_a << ','
                   << shape.axis_ratio_c_over_a << ',' << shape.triaxiality
                   << ',' << (shape.triaxiality_defined() ? 1 : 0) << '\n';
        }
    }
    output.publish();
}

} // namespace hyowon::app::nbody_analyze
