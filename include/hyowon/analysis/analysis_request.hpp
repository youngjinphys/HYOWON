#pragma once

#include "hyowon/analysis/analysis_resource_policy.hpp"
#include "hyowon/core/types.hpp"

#include <cstddef>
#include <optional>
#include <span>
#include <string>

namespace hyowon::analysis {

enum class FieldShotNoiseTreatment {
    Raw,
    SubtractCICAliasedPoisson,
};

// The command line of hyowon_analyze. Threads and the memory budget only choose
// how the work is executed. A zero count, an empty string and an empty optional
// mean that the option was not given.
struct AnalysisRequest {
    std::string snapshot_path;
    std::string output_directory;
    AnalysisResourcePolicy resource_policy{};

    int field_mesh{0};
    int bins{0};
    std::optional<bool> field_interlaced;
    std::optional<FieldShotNoiseTreatment> field_shot_noise_treatment;
    std::optional<core::Real> field_max_k_fraction_nyquist;

    bool skip_halos{false};
    std::optional<core::Real> fof_linking_length_b;
    std::size_t fof_min_particles{0};

    std::size_t peak_density_k_neighbors{0};
    std::size_t deblended_min_particles{0};
    std::optional<core::Real> peak_saddle_merge_ratio;
    bool write_standard_so{false};

    // In M_sun/h; the halo stage converts them to the native 1e10 M_sun/h.
    std::optional<core::Real> hmf_min_mass;
    std::optional<core::Real> hmf_max_mass;
    int hmf_bins{0};

    std::optional<core::Real> xi_min_radius;
    std::optional<core::Real> xi_max_radius;
    int xi_bins{0};
    std::string xi_binning;

    bool write_bispectrum{false};
    int bispectrum_bins{0};
    std::optional<core::Real> bispectrum_max_k_fraction_nyquist;

    std::string progenitor_snapshot;
    bool write_shapes{false};
    std::optional<bool> shape_use_reduced_tensor;
    int shape_max_iterations{0};
    std::optional<core::Real> shape_convergence_tolerance;

    bool write_tidal_web{false};
    std::optional<core::Real> tidal_web_gaussian_smoothing_radius_Mpc_h;
    std::optional<core::Real> tidal_web_lambda_threshold;

    std::string cross_snapshot;
    int cross_mesh{0};
    bool write_cross_phase_space_summary{false};
};

std::string analysis_request_usage();

AnalysisRequest parse_analysis_request(
    std::span<const std::string> arguments);

} // namespace hyowon::analysis
