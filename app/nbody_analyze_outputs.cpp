#include "nbody_analyze_outputs.hpp"

#include "hyowon/analysis/spectral_numeric.hpp"
#include "hyowon/io/checked_output_file.hpp"
#include "hyowon/io/output_schema.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hyowon::app::nbody_analyze {
namespace {

// Bytes below 0x20 as \u00XX, so that a value cannot start a new metadata line.
void put_metadata_byte(std::ostream& output, unsigned char value, bool quoted) {
    constexpr char hex_digits[] = "0123456789abcdef";
    if (value < 0x20U) {
        output << "\\u00";
        output.put(hex_digits[value >> 4U]);
        output.put(hex_digits[value & 0x0fU]);
        return;
    }
    if (quoted && (value == '\\' || value == '"')) output.put('\\');
    output.put(static_cast<char>(value));
}

// Writes `# key="path"` on one line: backslash and double quote are escaped
// with a backslash and bytes below 0x20 as \u00XX, so a path cannot split the
// metadata line.
void write_path_csv_metadata(
    std::ostream& output,
    std::string_view key,
    const std::filesystem::path& path) {
    output << "# " << key << "=\"";
    for (const unsigned char value : path.string()) {
        put_metadata_byte(output, value, true);
    }
    output << "\"\n";
}

} // namespace

void write_argument_csv_metadata(
    std::ostream& output,
    std::string_view key,
    std::string_view argument) {
    output << "# " << key << '=';
    for (const unsigned char value : argument) {
        put_metadata_byte(output, value, false);
    }
    output << '\n';
}

void write_particle_tracer_csv_metadata(std::ostream& output) {
    output << "# tracer_species=" << io::schema::VAL_PARTICLE_SPECIES << '\n'
           << "# tracer_interpretation="
           << io::schema::VAL_PARTICLE_INTERPRETATION << '\n'
           << "# mass_normalization="
           << io::schema::VAL_PARTICLE_MASS_NORMALIZATION << '\n'
           << "# baryons_separately_evolved="
           << io::schema::VAL_BARYONS_SEPARATELY_EVOLVED << '\n';
}

void write_single_snapshot_csv_metadata(
    std::ostream& output,
    const std::filesystem::path& source_snapshot,
    const io::SnapshotDescriptor& snapshot) {
    write_path_csv_metadata(output, "source_snapshot", source_snapshot);
    output << "# source_native_snapshot_object_sha256="
           << snapshot.native_snapshot_object_sha256 << '\n'
           << "# scale_factor=" << snapshot.scale_factor << '\n';
    write_particle_tracer_csv_metadata(output);
}

void write_particle_tracer_json_metadata(std::ostream& output) {
    output << "  \"tracer_species\": \""
           << io::schema::VAL_PARTICLE_SPECIES << "\",\n"
           << "  \"tracer_interpretation\": \""
           << io::schema::VAL_PARTICLE_INTERPRETATION << "\",\n"
           << "  \"mass_normalization\": \""
           << io::schema::VAL_PARTICLE_MASS_NORMALIZATION << "\",\n"
           << "  \"baryons_separately_evolved\": "
           << io::schema::VAL_BARYONS_SEPARATELY_EVOLVED << ",\n";
}

analysis::HaloShapeOptions requested_shape_options(
    const analysis::AnalysisRequest& request) {
    analysis::HaloShapeOptions options;
    options.use_reduced_tensor = *request.shape_use_reduced_tensor;
    options.max_iterations = request.shape_max_iterations;
    options.convergence_tolerance = *request.shape_convergence_tolerance;
    return options;
}

void write_shape_tensor_csv_metadata(
    std::ostream& output,
    std::string_view key_prefix,
    const analysis::HaloShapeOptions& options) {
    const auto line = [&](std::string_view key, const auto& value) {
        output << "# " << key_prefix << key << '=' << value << '\n';
    };
    line("use_reduced_tensor", options.use_reduced_tensor ? "true" : "false");
    line("tensor_weighting",
         options.use_reduced_tensor
             ? "mass_over_iterated_ellipsoidal_radius_squared" : "mass");
    line("reduced_zero_displacement_policy",
         "exclude_undefined_directional_numerator");
    line("directional_particle_count", "nonzero_displacement_members");
    line("reduced_iteration_initialization", "unreduced_tensor_eigenbasis");
    line("iteration_count",
         "requested_tensor_solve_iterations_excludes_reduced_bootstrap");
    line("projected_displacement_evaluation", "wide_real_dot_product");
    line("tensor_factorization", "streaming_qr_one_sided_svd");
    line("psd_preservation", "square_root_factorization");
    line("rank_determination", "exact_binary64_displacement_span_predicate");
    line("minimum_reduced_c_over_a", analysis::minimum_reduced_c_over_a);
    line("svd_termination",
         "strictly_decreasing_offdiagonal_gram_energy");
    line("numerical_failure_status", "solver_indeterminate");
    line("geometric_unavailable_statuses",
         "insufficient_particles,zero_spatial_extent,rank_deficient_reduced_metric");
    line("convergence_metric",
         "member_natural_log_relative_tensor_weight_pairwise_range");
    line("max_iterations", options.max_iterations);
    line("convergence_tolerance", options.convergence_tolerance);
}

void write_pk_csv(
    const std::filesystem::path& path,
    const std::vector<analysis::PowerSpectrumBin>& bins,
    const analysis::PowerSpectrumOptions& options,
    const analysis::AnalysisRequest& request,
    const io::SnapshotDescriptor& snapshot) {
    const int mesh_per_dimension = request.field_mesh;
    const core::Real box_size_Mpc_h = snapshot.box_size_Mpc_h;
    const std::size_t represented_shell_count = static_cast<std::size_t>(
        std::count_if(bins.begin(), bins.end(), [](const auto& bin) {
            return bin.mode_count != 0;
        }));

    io::CheckedOutputFile output(path, "native analysis product");
    const core::Real k_nyquist_h_Mpc = analysis::detail::wavenumber(
        0.5 * static_cast<core::Real>(mesh_per_dimension), box_size_Mpc_h);
    const core::Real evaluated_k_max_h_Mpc =
        analysis::detail::wavenumber(
            analysis::detail::nyquist_fraction_radius(
                options.max_k_fraction_nyquist, mesh_per_dimension),
            box_size_Mpc_h);
    const core::Real k_fundamental_h_Mpc =
        analysis::detail::wavenumber(1.0, box_size_Mpc_h);
    output << "# product_kind=analysis_pk\n";
    write_single_snapshot_csv_metadata(
        output, request.snapshot_path, snapshot);
    output << "# binning=logarithmic\n"
           << "# bin_convention=left_closed_right_open_last_closed\n"
           << "# field=particle_mass_weighted_density_contrast\n"
           << "# k_unit=h_per_Mpc\n"
           << "# power_unit=(Mpc_per_h)^3\n"
           << "# fourier_mode_normalization=forward_fft_divided_by_mesh_cell_count\n"
           << "# power_normalization=box_volume_times_mode_norm_squared\n"
           << "# shell_count=" << options.num_bins << '\n'
           << "# represented_shell_count=" << represented_shell_count << '\n'
           << "# empty_shell_count="
           << bins.size() - represented_shell_count << '\n'
           << "# mesh_per_dimension=" << mesh_per_dimension << '\n'
           << "# k_fundamental_h_Mpc=" << k_fundamental_h_Mpc << '\n'
           << "# k_nyquist_h_Mpc=" << k_nyquist_h_Mpc << '\n'
           << "# evaluated_k_max_h_Mpc=" << evaluated_k_max_h_Mpc
           << '\n'
           << "# max_k_fraction_nyquist="
           << options.max_k_fraction_nyquist << '\n'
           << "# mass_assignment=CIC\n"
           << "# interlaced="
           << (options.interlaced ? "true" : "false") << '\n'
           << "# shot_noise_subtracted="
           << (options.subtract_shot_noise ? "true" : "false") << '\n'
           << "# shot_noise_reference="
           << bins.front().shot_noise_reference << '\n'
           << "# shot_noise_reference_kind="
              "box_volume_times_sum_of_squared_masses_over_squared_total_mass\n"
           << "# shot_noise_subtraction_model="
           << (options.subtract_shot_noise
                   ? (options.interlaced
                          ? "cic_alias_factor_interlaced_half_cell_diagonal_shift"
                          : "cic_alias_factor_noninterlaced")
                   : "none")
           << '\n'
           << "# cic_window_deconvolved_for_p_corrected=true\n"
           << "# signal_aliasing_removed=false\n"
           << "shell_index,k_low,k_mean,k_high,p_raw,p_corrected,mode_count,"
              "mean_cic_power_deconvolution_factor\n";
    for (std::size_t shell_index = 0; shell_index < bins.size(); ++shell_index) {
        const auto& bin = bins[shell_index];
        if (bin.mode_count == 0) continue;
        output << shell_index << ',' << bin.k_low << ',' << bin.k_mean << ','
               << bin.k_high
               << ',' << bin.p_raw << ',' << bin.p_corrected << ','
               << bin.mode_count << ','
               << bin.mean_cic_power_deconvolution_factor << '\n';
    }
    output.publish();
}

void write_hmf_csv(
    const std::filesystem::path& path,
    const analysis::HaloMassFunctionResult& hmf,
    const analysis::AnalysisRequest& request,
    const io::SnapshotDescriptor& snapshot) {
    io::CheckedOutputFile output(path, "native analysis product");
    output << "# product_kind=analysis_fof_candidate_hmf\n";
    write_single_snapshot_csv_metadata(
        output, request.snapshot_path, snapshot);
    output << "# object_kind=fof_candidate\n"
           << "# selection=periodic_friends_of_friends\n"
           << "# fof_linking_length_b=" << *request.fof_linking_length_b << '\n'
           << "# fof_min_particles=" << request.fof_min_particles << '\n'
           << "# mass_definition=" 
           << io::schema::VAL_FOF_MASS_DEFINITION << '\n'
           << "# mass_unit=1e10_Msun_per_h\n"
           << "# volume=" << hmf.volume << '\n'
           << "# volume_unit=(Mpc/h)^3\n"
           << "# binning=logarithmic\n"
           << "# bin_convention=left_closed_right_open_last_closed\n"
           << "# bin_count=" << hmf.bins.size() << '\n'
           << "# delta_ln_mass=" << hmf.delta_ln_mass << '\n'
           << "# input_halo_count=" << hmf.input_halo_count << '\n'
           << "# underflow_count=" << hmf.underflow_count << '\n'
           << "# overflow_count=" << hmf.overflow_count << '\n'
           << "# poisson_error_definition=sqrt_count_over_volume_delta_ln_mass\n"
           << "# sample_variance_modeled=false\n"
           << "# poisson_error_is_confidence_interval=false\n"
           << "mass_low,mass_high,mass_geometric_mean,count,"
              "number_density_per_ln_mass,poisson_error_per_ln_mass\n";
    for (const auto& bin : hmf.bins) {
        output << bin.mass_low << ',' << bin.mass_high << ','
               << bin.mass_geometric_mean << ',' << bin.count << ','
               << bin.number_density_per_ln_mass << ','
               << bin.poisson_error_per_ln_mass << '\n';
    }
    output.publish();
}

void write_xi_csv(
    const std::filesystem::path& path,
    const analysis::TwoPointResult& xi,
    const analysis::AnalysisRequest& request,
    const io::SnapshotDescriptor& snapshot) {
    io::CheckedOutputFile output(path, "native analysis product");
    output << "# product_kind=analysis_fof_candidate_xi\n";
    write_single_snapshot_csv_metadata(
        output, request.snapshot_path, snapshot);
    output << "# object_kind=fof_candidate\n"
           << "# selection=periodic_friends_of_friends\n"
           << "# fof_linking_length_b=" << *request.fof_linking_length_b << '\n'
           << "# fof_min_particles=" << request.fof_min_particles << '\n'
           << "# center=fof_candidate_periodic_intrinsic_mass_weighted_com\n"
           << "# radius_unit=Mpc_per_h\n"
           << "# box_size_Mpc_h=" << snapshot.box_size_Mpc_h << '\n'
           << "# estimator=periodic_analytic_shell\n"
           << "# input_point_count=" << xi.point_count << '\n'
           << "# dd_pair_count_in_range="
           << xi.pair_count_in_range << '\n'
           << "# binning="
           << request.xi_binning << '\n'
           << "# bin_convention=lower_inclusive_upper_exclusive\n"
           << "# reference_measure=exact_uniform_periodic_shell_rmax_le_half_box\n"
           << "# tracer=fof_candidate_all_centers\n"
           << "radius_low,radius_high,radius_midpoint,"
              "dd_raw,dd_normalized,expected_uniform_pair_probability,xi\n";
    for (const auto& bin : xi.bins) {
        output << bin.radius_low << ',' << bin.radius_high << ','
               << bin.radius_midpoint << ',' << bin.pair_count << ','
               << bin.pair_fraction << ','
               << bin.expected_pair_probability << ',' << bin.xi << '\n';
    }
    output.publish();
}

void write_bispectrum_csv(
    const std::filesystem::path& path,
    const std::vector<analysis::BispectrumBin>& bins,
    const analysis::BispectrumOptions& options,
    const analysis::AnalysisRequest& request,
    const io::SnapshotDescriptor& snapshot) {
    const int analysis_mesh = request.field_mesh;
    const core::Real box_size_Mpc_h = snapshot.box_size_Mpc_h;
    const auto shell_is_represented = [](const auto& bin) {
        return std::round(bin.closed_triad_count_estimate) > 0.0;
    };
    const std::size_t represented_shell_count = static_cast<std::size_t>(
        std::count_if(
            bins.begin(), bins.end(), shell_is_represented));
    if (represented_shell_count == 0) {
        throw std::invalid_argument(
            "Bispectrum output requires at least one represented shell");
    }
    io::CheckedOutputFile output(path, "native analysis product");
    const core::Real k_nyquist_h_Mpc = analysis::detail::wavenumber(
        0.5 * static_cast<core::Real>(analysis_mesh), box_size_Mpc_h);
    const core::Real configured_k_max_h_Mpc =
        analysis::detail::wavenumber(
            analysis::detail::nyquist_fraction_radius(
                options.max_k_fraction_nyquist, analysis_mesh),
            box_size_Mpc_h);
    output << "# product_kind=analysis_bispectrum\n";
    write_single_snapshot_csv_metadata(
        output, request.snapshot_path, snapshot);
    output << "# shell_index_base=0\n"
           << "# analysis_mesh=" << analysis_mesh << '\n'
           << "# estimator=equilateral_log_shell_fft_indicator_contraction\n"
           << "# mass_assignment=CIC\n"
           << "# cic_window_deconvolution_for_B_corrected=true\n"
           << "# interlaced=false\n"
           << "# signal_aliasing_removed=false\n"
           << "# poisson_shot_noise_subtracted_for_B_corrected=true\n"
           << "# bispectrum_shot_noise_model=continuum_poisson_approximation\n"
           << "# three_point_shot_aliasing_removed=false\n"
           << "# shot_noise_power_weighting=ordered_closed_triads\n"
           << "# closed_triad_count_kind=floating_fft_indicator_contraction\n"
           << "# closed_triad_integer_residual=absolute_distance_to_nearest_integer_no_acceptance_threshold\n"
           << "# requested_shell_count=" << bins.size() << '\n'
           << "# represented_shell_count=" << represented_shell_count << '\n'
           << "# omitted_shell_count="
           << bins.size() - represented_shell_count << '\n'
           << "# omitted_shell_policy=nearest_integer_closed_triad_count_nonpositive\n"
           << "# max_k_fraction_nyquist="
           << options.max_k_fraction_nyquist << '\n'
           << "# k_nyquist_h_Mpc=" << k_nyquist_h_Mpc << '\n'
           << "# configured_k_max_h_Mpc=" << configured_k_max_h_Mpc
           << '\n'
           << "k_mean,B_raw,B_corrected,closed_triad_count_estimate,"
              "closed_triad_integer_residual,shell_index\n";
    for (std::size_t index = 0; index < bins.size(); ++index) {
        const auto& bin = bins[index];
        if (shell_is_represented(bin)) {
            output << bin.k_mean << ',' << bin.B_raw << ','
                   << bin.B_corrected << ','
                   << bin.closed_triad_count_estimate << ','
                   << bin.closed_triad_integer_residual << ','
                   << index << '\n';
        }
    }
    output.publish();
}

void write_pair_links_json(
    const std::filesystem::path& path,
    const halo::PairLinkSet& pair_links,
    const analysis::AnalysisRequest& request,
    const io::SnapshotDescriptor& earlier_snapshot,
    const io::SnapshotDescriptor& later_snapshot) {
    io::CheckedOutputFile output(path, "native analysis product");
    output << "{\n"
           << "  \"product_kind\": \"analysis_pair_links\",\n";
    write_particle_tracer_json_metadata(output);
    output << "  \"object_kind\": \"fof_candidate\",\n"
           << "  \"candidate_selection\": \"periodic_friends_of_friends\",\n"
           << "  \"fof_linking_length_b\": " << *request.fof_linking_length_b << ",\n"
           << "  \"fof_min_particles\": " << request.fof_min_particles << ",\n"
           << "  \"earlier_native_snapshot_object_sha256\": \""
           << earlier_snapshot.native_snapshot_object_sha256 << "\",\n"
           << "  \"later_native_snapshot_object_sha256\": \""
           << later_snapshot.native_snapshot_object_sha256 << "\",\n"
           << "  \"method\": \"stable_particle_id_overlap_two_snapshots\",\n"
           << "  \"earlier_scale_factor\": " << earlier_snapshot.scale_factor << ",\n"
           << "  \"later_scale_factor\": " << later_snapshot.scale_factor << ",\n"
           << "  \"links\": [\n";
    for (std::size_t index = 0; index < pair_links.links.size(); ++index) {
        const auto& link = pair_links.links[index];
        output << "    {\"earlier_candidate_id\": "
               << link.earlier_candidate_id
               << ", \"later_candidate_id\": "
               << link.later_candidate_id
               << ", \"shared_particle_count\": "
               << link.shared_particle_count
               << ", \"earlier_shared_fraction\": "
               << link.earlier_shared_fraction
               << ", \"later_shared_fraction\": "
               << link.later_shared_fraction
               << ", \"primary_earlier_candidate_for_later\": "
               << (link.is_primary_earlier_candidate_for_later
                    ? "true" : "false")
               << ", \"unambiguous_forward_match\": "
               << (link.is_unambiguous_forward_match ? "true" : "false")
               << ", \"ambiguous\": "
               << (link.is_ambiguous ? "true" : "false") << "}"
               << (index + 1 < pair_links.links.size() ? "," : "") << '\n';
    }
    const auto write_ids = [&](const auto& ids) {
        const char* separator = "";
        for (const auto id : ids) {
            output << separator << id;
            separator = ", ";
        }
    };
    output << "  ],\n  \"unmatched_earlier_candidate_ids\": [";
    write_ids(pair_links.unmatched_earlier_candidate_ids);
    output << "],\n  \"new_later_candidate_ids\": [";
    write_ids(pair_links.new_later_candidate_ids);
    output << "],\n  \"link_count\": " << pair_links.links.size()
           << "\n}\n";
    output.publish();
}

} // namespace hyowon::app::nbody_analyze
