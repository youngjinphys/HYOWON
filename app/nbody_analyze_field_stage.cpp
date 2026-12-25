#include "nbody_analyze_field_stage.hpp"

#include "nbody_analyze_outputs.hpp"

#include "hyowon/analysis/bispectrum.hpp"
#include "hyowon/analysis/field_cross_correlation.hpp"
#include "hyowon/analysis/filament_statistics.hpp"
#include "hyowon/analysis/matter_power_spectrum.hpp"
#include "hyowon/analysis/phase_space_cross.hpp"
#include "hyowon/analysis/spectral_numeric.hpp"
#include "hyowon/io/checked_output_file.hpp"
#include "hyowon/io/output_schema.hpp"
#include "hyowon/io/snapshot_descriptor.hpp"

#include <cstddef>
#include <cstdint>
#include <utility>

namespace hyowon::app::nbody_analyze {

void run_field_statistics_stage(
    const analysis::AnalysisRequest& request,
    const io::SnapshotDescriptor& snapshot,
    const io::AnalysisSnapshot* cross,
    const core::ParticleStore& particles,
    const std::filesystem::path& output_directory) {
    const core::Real box_size = snapshot.box_size_Mpc_h;
    const int field_mesh = request.field_mesh;
    const bool field_interlaced = *request.field_interlaced;

    {
        analysis::PowerSpectrumOptions options;
        options.num_bins = request.bins;
        options.subtract_shot_noise =
            request.field_shot_noise_treatment
            == analysis::FieldShotNoiseTreatment::SubtractCICAliasedPoisson;
        options.interlaced = field_interlaced;
        options.max_k_fraction_nyquist =
            *request.field_max_k_fraction_nyquist;
        const auto bins = analysis::compute_pk(
            box_size, field_mesh, particles, options);
        write_pk_csv(
            output_directory / "analysis_pk.csv",
            bins,
            options,
            request,
            snapshot);
    }

    if (cross != nullptr) {
        const io::SnapshotDescriptor& other_descriptor = cross->descriptor;
        const int mesh = request.cross_mesh;
        const core::Real other_a = other_descriptor.scale_factor;
        auto other = cross->read_particles(request.resource_policy.memory_budget_bytes());

        if (request.write_cross_phase_space_summary) {
            const auto phase_space =
                analysis::compare_phase_space_by_stable_id(
                    other,
                    particles,
                    snapshot.scale_factor,
                    box_size,
                    snapshot.particles_per_dimension);

            const auto phase_path =
                output_directory / "analysis_phase_space_cross.csv";
            io::CheckedOutputFile phase_output(phase_path, "phase-space cross analysis product");
            phase_output << "# product_kind=analysis_phase_space_cross\n";
            write_argument_csv_metadata(
                phase_output, "reference_snapshot", request.cross_snapshot);
            write_argument_csv_metadata(
                phase_output, "candidate_snapshot", request.snapshot_path);
            phase_output
                         << "# comparison_basis="
                            "same_epoch_exact_stable_particle_id_and_mass_correspondence_in_shared_periodic_volume\n"
                         << "# reference_native_snapshot_object_sha256="
                         << other_descriptor.native_snapshot_object_sha256 << '\n'
                         << "# candidate_native_snapshot_object_sha256="
                         << snapshot.native_snapshot_object_sha256 << '\n';
            write_particle_tracer_csv_metadata(phase_output);
            phase_output
                << "# reference_a=" << other_a << '\n'
                << "# candidate_a=" << snapshot.scale_factor << '\n'
                << "# particle_matching="
                   "reference_stable_id_sorted_index_binary_search_candidate_ids\n"
                << "# particle_mass_match=exact_binary64_per_stable_particle_id\n"
                << "# particles_per_dimension="
                << snapshot.particles_per_dimension << '\n'
                << "# position_difference="
                   "candidate_minus_reference_periodic_minimum_image_per_component\n"
                << "# minimum_image_interval=[-L/2,L/2)\n"
                << "# minimum_image_tie="
                   "positive_half_box_maps_to_negative_half_box\n"
                << "# position_normalization=mean_particle_spacing_L_over_N\n"
                << "# position_interpretation="
                   "instantaneous_shortest_periodic_separation_not_unwrapped_trajectory_path_length\n"
                << "# canonical_momentum_difference="
                   "candidate_minus_reference_particle_store_p\n"
                << "# canonical_momentum_convention="
                << io::schema::VAL_MOMENTUM_CONVENTION << '\n'
                << "# canonical_momentum_unit=a_times_km_per_s\n"
                << "# velocity_difference="
                   "same_epoch_candidate_minus_reference_peculiar_velocity\n"
                << "# velocity_reconstruction="
                   "reported_momentum_rms_and_max_divided_by_common_scale_factor_a\n"
                << "# velocity_unit=km_per_s\n"
                << "# rms_accumulation="
                   "position_and_canonical_momentum_use_exact_positive_binary64_sum_of_squares_round_once_velocity_is_derived_from_momentum_at_common_epoch\n"
                << "# exact_binary64_phase_space_equal_scope="
                   "stable_id_matched_position_and_canonical_momentum_components\n"
                << "particle_count,position_rms_mean_spacing,"
                   "position_max_mean_spacing,canonical_momentum_rms_a_km_s,"
                   "canonical_momentum_max_a_km_s,velocity_rms_km_s,velocity_max_km_s,"
                   "exact_binary64_phase_space_equal\n"
                << phase_space.particle_count << ','
                << phase_space.position_rms_mean_spacing << ','
                << phase_space.position_max_mean_spacing << ','
                << phase_space.canonical_momentum_rms_a_km_s << ','
                << phase_space.canonical_momentum_max_a_km_s << ','
                << phase_space.velocity_rms_km_s << ','
                << phase_space.velocity_max_km_s << ','
                << (phase_space.exact_binary64_phase_space_equal ? "true" : "false")
                << '\n';
            phase_output.publish();
        }

        analysis::FieldComparisonOptions options;
        options.num_bins = request.bins;
        options.interlaced = field_interlaced;
        // The limit and thus the shells are those of the P(k) product.
        options.max_radius = analysis::detail::nyquist_fraction_radius(
            *request.field_max_k_fraction_nyquist, field_mesh);
        const auto summary = analysis::compare_fields(
            box_size, mesh, std::move(other), particles, options);
        std::size_t represented_shell_count = 0;
        for (const auto& bin : summary.bins) {
            if (bin.mode_count != 0) ++represented_shell_count;
        }

        const auto path = output_directory / "analysis_field_cross.csv";
        io::CheckedOutputFile output(path, "field-cross analysis product");
        output << "# product_kind=analysis_field_cross\n";
        write_argument_csv_metadata(
            output, "reference_snapshot", request.cross_snapshot);
        write_argument_csv_metadata(
            output, "candidate_snapshot", request.snapshot_path);
        output << "# comparison_basis=shared_periodic_volume_and_phase_space_semantics\n"
               << "# reference_native_snapshot_object_sha256="
               << other_descriptor.native_snapshot_object_sha256 << '\n'
               << "# candidate_native_snapshot_object_sha256="
               << snapshot.native_snapshot_object_sha256 << '\n';
        write_particle_tracer_csv_metadata(output);
        output << "# reference_producer_pm_mesh_per_dimension="
               << other_descriptor.pm_mesh_per_dimension << '\n'
               << "# candidate_producer_pm_mesh_per_dimension="
               << snapshot.pm_mesh_per_dimension << '\n'
               << "# comparison_support_basis=primary_field_absolute_k_max\n"
               << "# binning=logarithmic\n"
               << "# bin_convention=left_closed_right_open_last_closed\n"
               << "# shell_count=" << summary.bins.size() << '\n'
               << "# represented_shell_count=" << represented_shell_count << '\n'
               << "# empty_shell_count="
               << summary.bins.size() - represented_shell_count << '\n'
               << "# estimator_mesh_per_dimension=" << mesh << '\n'
               << "# k_fundamental_h_Mpc=" << summary.k_fundamental << '\n'
               << "# k_nyquist_h_Mpc=" << summary.k_nyquist << '\n'
               << "# primary_field_evaluated_k_max_h_Mpc="
               << summary.evaluated_k_max << '\n'
               << "# reference_a=" << other_a << '\n'
               << "# candidate_a=" << snapshot.scale_factor << '\n'
               << "# mass_assignment=CIC\n"
               << "# field=particle_mass_weighted_density_contrast\n"
               << "# k_unit=h_per_Mpc\n"
               << "# power_unit=(Mpc_per_h)^3\n"
               << "# fourier_mode_normalization=forward_fft_divided_by_mesh_cell_count\n"
               << "# power_normalization=box_volume_times_mode_product\n"
               << "# cic_window_deconvolution="
                  "per_mode_amplitude_divided_by_full_3d_CIC_window_before_auto_cross_and_residual_power\n"
               << "# interlaced=" << (options.interlaced ? "true" : "false") << '\n'
               << "# shot_noise_subtracted=false\n"
               << "# signal_aliasing_removed=false\n"
               << "# max_k_fraction_nyquist="
               << summary.evaluated_k_max / summary.k_nyquist << '\n'
               << "# p_delta_definition="
                  "direct_shell_mean_power_of_candidate_minus_reference_fourier_mode\n"
               << "# delta_p_fraction_definition=p_candidate_over_p_reference_minus_one\n"
               << "# transfer_amplitude_ratio_definition=sqrt_p_candidate_over_p_reference\n"
               << "# e_delta_definition=sqrt_p_delta_over_p_reference\n"
               << "# relative_metric_policy="
                  "valid_only_when_relative_metrics_defined_is_true\n"
               << "# correlation_policy=raw_floating_ratio_not_clamped_to_unit_interval\n"
               << "# correlation_defined_policy="
                  "false_when_geometric_auto_power_normalization_is_zero\n"
               << "# absolute_cauchy_excess=max(0,abs(r_k)-1)_diagnostic_only_when_correlation_defined\n"
               << "# global_reference_mode_rms=" << summary.reference_rms << '\n'
               << "# global_residual_mode_rms=" << summary.residual_rms << '\n'
               << "# global_mode_rms_definition="
                  "hermitian_multiplicity_weighted_rms_of_cic_deconvolved_density_contrast_fourier_mode_amplitudes_over_evaluated_nonzero_k_support\n"
               << "# normalized_residual_definition="
                  "global_residual_mode_rms_over_global_reference_mode_rms\n"
               << "# normalized_residual_policy="
                  "valid_only_when_normalized_residual_defined_is_true\n"
               << "# normalized_residual=" << summary.normalized_residual
               << '\n'
               << "# normalized_residual_defined="
               << (summary.normalized_residual_defined ? "true" : "false")
               << '\n'
               << "shell_index,k_low,k_mean,k_high,p_reference,p_candidate,p_cross,p_delta,"
                  "delta_p_fraction,transfer_amplitude_ratio,e_delta,relative_metrics_defined,"
                  "r_k,correlation_defined,absolute_cauchy_excess,mode_count\n";
        for (const auto& bin : summary.bins) {
            if (bin.mode_count == 0) continue;
            output << bin.shell_index << ','
                   << bin.k_low << ',' << bin.k_mean << ',' << bin.k_high
                   << ',' << bin.p_a << ',' << bin.p_b
                   << ',' << bin.p_cross << ',' << bin.p_delta
                   << ',' << bin.delta_p_fraction
                   << ',' << bin.transfer_amplitude_ratio
                   << ',' << bin.e_delta
                   << ',' << (bin.relative_metrics_defined ? "true" : "false")
                   << ',' << bin.r
                   << ',' << (bin.correlation_defined ? "true" : "false")
                   << ',' << bin.absolute_cauchy_excess
                   << ',' << bin.mode_count << '\n';
        }
        output.publish();
    }

    if (request.write_tidal_web) {
        analysis::TidalWebOptions options;
        options.mesh_size = field_mesh;
        options.gaussian_smoothing_radius =
            *request.tidal_web_gaussian_smoothing_radius_Mpc_h;
        options.lambda_threshold = *request.tidal_web_lambda_threshold;
        const auto summary = analysis::classify_tidal_web(
            box_size, particles, options);
        const auto path = output_directory / "analysis_tidal_web.json";
        io::CheckedOutputFile output(path, "tidal-web analysis product");
        output << "{\n"
               << "  \"product_kind\": \"analysis_tidal_web\",\n"
               << "  \"source_native_snapshot_object_sha256\": \""
               << snapshot.native_snapshot_object_sha256 << "\",\n"
               << "  \"scale_factor\": " << snapshot.scale_factor << ",\n";
        write_particle_tracer_json_metadata(output);
        output << "  \"mesh_per_dimension\": " << options.mesh_size << ",\n"
               << "  \"mesh_matches_simulation\": "
               << (static_cast<std::uint64_t>(field_mesh)
                        == snapshot.pm_mesh_per_dimension
                    ? "true"
                    : "false")
               << ",\n"
               << "  \"spectral_filter\": \"gaussian_exp_minus_k2R2_over_2\",\n"
               << "  \"gaussian_smoothing_radius_Mpc_h\": "
               << options.gaussian_smoothing_radius << ",\n"
               << "  \"lambda_threshold\": " << options.lambda_threshold << ",\n"
               << "  \"void_volume_fraction\": "
               << summary.void_volume_fraction << ",\n"
               << "  \"sheet_volume_fraction\": "
               << summary.sheet_volume_fraction << ",\n"
               << "  \"filament_volume_fraction\": "
               << summary.filament_volume_fraction << ",\n"
               << "  \"node_volume_fraction\": "
               << summary.node_volume_fraction << "\n}\n";
        output.publish();
    }

    if (request.write_bispectrum) {
        analysis::BispectrumOptions options;
        options.num_k_bins = request.bispectrum_bins;
        options.max_k_fraction_nyquist =
            *request.bispectrum_max_k_fraction_nyquist;
        const auto bins = analysis::compute_equilateral_bispectrum(
            box_size, field_mesh, particles, options);
        write_bispectrum_csv(
            output_directory / "analysis_bispectrum.csv",
            bins,
            options,
            request,
            snapshot);
    }
}

} // namespace hyowon::app::nbody_analyze
