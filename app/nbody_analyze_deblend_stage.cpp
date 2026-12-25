#include "nbody_analyze_deblend_stage.hpp"
#include "nbody_analyze_named_so_products.hpp"
#include "nbody_analyze_outputs.hpp"

#include "hyowon/analysis/halo_membership_catalog.hpp"
#include "hyowon/halo/density_peak_deblender.hpp"
#include "hyowon/halo/standard_so_evaluator.hpp"
#include "hyowon/io/checked_output_file.hpp"

namespace hyowon::app::nbody_analyze {
namespace {

std::vector<core::ParticleId> member_ids(
    const core::ParticleStore& particles,
    const std::vector<std::size_t>& indices) {
    const auto ids = particles.get_ids();
    std::vector<core::ParticleId> result;
    result.reserve(indices.size());
    for (const std::size_t index : indices) result.push_back(ids[index]);
    return result;
}

} // namespace

void run_deblended_host_stage(
    const analysis::AnalysisRequest& request,
    const io::SnapshotDescriptor& snapshot,
    const core::ParticleStore& particles,
    const std::vector<halo::FoFMembership>& candidates,
    const std::filesystem::path& output_directory) {
    const std::size_t k_neighbors = request.peak_density_k_neighbors;
    const core::Real merge_ratio = *request.peak_saddle_merge_ratio;
    const core::Real box_size = snapshot.box_size_Mpc_h;

    const auto peaks_path = output_directory / "analysis_density_peaks_all.csv";
    const auto hosts_path = output_directory / "analysis_deblended_hosts_all.csv";
    const auto membership_path =
        output_directory / "analysis_halo_membership_views.hdf5";
    io::CheckedOutputFile peaks_output(peaks_path, "deblended host analysis product");
    io::CheckedOutputFile hosts_output(hosts_path, "deblended host analysis product");
    analysis::HaloMembershipCatalogWriter membership_output(
        membership_path, request, snapshot);

    peaks_output << "# product_kind=analysis_density_peaks_all\n";
    write_single_snapshot_csv_metadata(
        peaks_output, request.snapshot_path, snapshot);
    peaks_output
        << "# parent_object_kind=fof_candidate\n"
        << "# fof_linking_length_b=" << *request.fof_linking_length_b << '\n'
        << "# fof_min_particles=" << request.fof_min_particles << '\n'
        << "# method=fixed_k_periodic_density_ascent_with_discrete_saddle_merging\n"
        << "# k_neighbors=" << k_neighbors << "\n"
        << "# saddle_to_lower_peak_merge_ratio=" << merge_ratio << "\n"
        << "# saddle_merge_rule=" << halo::peak_saddle_merge_rule << '\n'
        << "candidate_id,peak_particle_id,peak_particle_index,x,y,z,density,"
           "retained_as_host,merged_into_peak_particle_id\n";
    hosts_output << "# product_kind=analysis_deblended_hosts_all\n";
    write_single_snapshot_csv_metadata(
        hosts_output, request.snapshot_path, snapshot);
    hosts_output
        << "# parent_object_kind=fof_candidate\n"
        << "# fof_linking_length_b=" << *request.fof_linking_length_b << '\n'
        << "# fof_min_particles=" << request.fof_min_particles << '\n'
        << "# peak_density_k_neighbors=" << k_neighbors << '\n'
        << "# peak_saddle_merge_ratio=" << merge_ratio << '\n'
        << "# saddle_merge_rule=" << halo::peak_saddle_merge_rule << '\n'
        << "# center=density_peak_particle\n"
        << "# membership=deblended_density_basin_all\n"
        << "# membership_product=analysis_halo_membership_views.hdf5\n"
        << "# minimum_host_particles=" << request.deblended_min_particles << "\n"
        << "candidate_id,seed_id,peak_particle_id,peak_particle_index,x,y,z,"
           "peak_density,particle_count,meets_minimum_particle_count\n";

    std::vector<halo::NamedSOSeed> seeds;
    for (const auto& candidate : candidates) {
        const auto peaks = halo::deblend_density_peaks(
            particles, candidate, box_size, k_neighbors, merge_ratio);
        std::size_t next_seed_id = 0;
        for (const auto& peak : peaks) {
            const bool retained = !peak.merged_into_peak_particle_id.has_value();
            peaks_output << candidate.id << ',' << peak.peak_particle_id
                         << ',' << peak.peak_particle_index << ','
                         << peak.position.x << ',' << peak.position.y << ','
                         << peak.position.z << ',' << peak.density << ','
                         << (retained ? 1 : 0) << ',';
            if (!retained) peaks_output << *peak.merged_into_peak_particle_id;
            peaks_output << '\n';
            if (!retained) continue;

            const std::size_t seed_id = next_seed_id++;
            const std::size_t particle_count = peak.particle_indices.size();
            const bool selected = particle_count >= request.deblended_min_particles;
            hosts_output << candidate.id << ',' << seed_id << ','
                         << peak.peak_particle_id << ','
                         << peak.peak_particle_index << ','
                         << peak.position.x << ',' << peak.position.y << ','
                         << peak.position.z << ',' << peak.density << ','
                         << particle_count << ',' << (selected ? 1 : 0) << '\n';
            membership_output.append_deblended_density_basin(
                candidate.id,
                seed_id,
                peak.peak_particle_id,
                member_ids(particles, peak.particle_indices));
            if (selected) {
                seeds.push_back({
                    candidate.id, seed_id, peak.peak_particle_id, peak.position});
            }
        }
    }
    peaks_output.publish();
    hosts_output.publish();

    const auto evaluations = halo::evaluate_standard_so(
        halo::SOContext{
            box_size,
            snapshot.omega_m,
            snapshot.omega_lambda,
            request.resource_policy.memory_budget_bytes()},
        particles,
        seeds,
        snapshot.scale_factor);
    write_standard_so_csv(
        output_directory / "analysis_standard_so.csv",
        evaluations,
        request,
        snapshot);
    write_standard_so_derived_products(
        output_directory / "analysis_standard_so_derived.csv",
        particles,
        membership_output,
        evaluations,
        request,
        snapshot);
    membership_output.finalize();
}

} // namespace hyowon::app::nbody_analyze
