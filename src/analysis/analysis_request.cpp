#include "hyowon/analysis/analysis_request.hpp"
#include "hyowon/math/decimal_real.hpp"

#include <charconv>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_set>

namespace hyowon::analysis {
namespace {

const std::string& next_value(
    std::size_t& index,
    std::span<const std::string> arguments,
    std::string_view option) {
    if (index + 1 >= arguments.size() || arguments[index + 1].empty()) {
        throw std::invalid_argument(std::string(option) + " requires a non-empty value");
    }
    return arguments[++index];
}

// A positive base-10 integer that T holds, with at most a leading plus sign.
template <typename T>
T positive_integer(std::string_view value, std::string_view option) {
    // from_chars reads no plus sign.
    const char* const first = value.data() + (value.starts_with('+') ? 1 : 0);
    const char* const last = value.data() + value.size();
    T result{};
    const auto [end, error] = std::from_chars(first, last, result);
    if (error != std::errc{} || end != last || !(result > 0)) {
        throw std::invalid_argument(
            std::string(option) + " requires a positive base-10 integer of at most "
            + std::to_string(std::numeric_limits<T>::max()));
    }
    return result;
}

core::Real finite_real(const std::string& value, std::string_view option) {
    if (auto parsed = math::decimal_real(value)) return *parsed;
    throw std::invalid_argument(
        std::string(option) + " requires a finite decimal floating-point value");
}

void validate(const AnalysisRequest& r) {
    if (r.output_directory.empty()) {
        throw std::invalid_argument(
            "Native analysis requires an explicit non-empty --output-directory naming a new execution directory");
    }
    if (r.field_mesh == 0) {
        throw std::invalid_argument(
            "Native field analysis requires explicit positive --field-mesh");
    }
    if (r.bins == 0) {
        throw std::invalid_argument(
            "Native field analysis requires explicit positive --bins");
    }
    if (!r.field_interlaced.has_value()) {
        throw std::invalid_argument(
            "Native field analysis requires explicit --field-interlacing interlaced|single-grid");
    }
    if (!r.field_shot_noise_treatment.has_value()) {
        throw std::invalid_argument(
            "Native field analysis requires explicit --field-shot-noise raw|subtract-cic-aliased-poisson");
    }
    if (!r.field_max_k_fraction_nyquist.has_value()) {
        throw std::invalid_argument(
            "Native field analysis requires explicit --field-max-k-fraction-nyquist; this declares estimator support, not a trust threshold");
    }
    if (*r.field_max_k_fraction_nyquist <= 0.0
        || *r.field_max_k_fraction_nyquist > 1.0) {
        throw std::invalid_argument(
            "--field-max-k-fraction-nyquist must be finite and lie in (0,1]");
    }

    const bool any_deblend = r.peak_density_k_neighbors != 0
        || r.deblended_min_particles != 0
        || r.peak_saddle_merge_ratio.has_value();
    if (!r.skip_halos) {
        if (!r.fof_linking_length_b.has_value()
            || *r.fof_linking_length_b <= 0.0) {
            throw std::invalid_argument(
                "Halo analysis requires explicit positive --fof-linking-length-b");
        }
        if (r.fof_min_particles == 0) {
            throw std::invalid_argument(
                "Halo analysis requires explicit positive --fof-min-particles");
        }
    } else if (r.fof_linking_length_b.has_value()
               || r.fof_min_particles != 0 || any_deblend) {
        throw std::invalid_argument(
            "FoF/deblending parameters cannot be combined with --skip-halos");
    }

    if (r.write_standard_so) {
        if (r.skip_halos) {
            throw std::invalid_argument(
                "--standard-so cannot be combined with --skip-halos");
        }
        if (r.peak_density_k_neighbors == 0
            || r.deblended_min_particles == 0
            || !r.peak_saddle_merge_ratio.has_value()) {
            throw std::invalid_argument(
                "--standard-so requires explicit density-peak neighbor, minimum-particle, and saddle-merge parameters");
        }
        if (*r.peak_saddle_merge_ratio < 0.0
            || *r.peak_saddle_merge_ratio > 1.0) {
            throw std::invalid_argument(
                "--peak-saddle-merge-ratio must lie in [0,1]");
        }
        // Every FoF candidate then has the k neighbors that its peaks need.
        if (r.fof_min_particles <= r.peak_density_k_neighbors) {
            throw std::invalid_argument(
                "--standard-so requires --fof-min-particles above --peak-density-k-neighbors");
        }
    } else if (any_deblend) {
        throw std::invalid_argument(
            "Density-peak/deblending parameters require --standard-so");
    }

    if (r.hmf_min_mass.has_value() != r.hmf_max_mass.has_value()) {
        throw std::invalid_argument(
            "--hmf-min-mass and --hmf-max-mass must be specified together");
    }
    if (r.hmf_min_mass.has_value()) {
        if (r.hmf_bins == 0) {
            throw std::invalid_argument(
                "HMF output requires explicit positive --hmf-bins");
        }
        // No halo lies outside these limits. Between them the quotient of two
        // masses is finite.
        if (*r.hmf_min_mass < 1e-100 || *r.hmf_max_mass > 1e100
            || *r.hmf_max_mass <= *r.hmf_min_mass || r.skip_halos) {
            throw std::invalid_argument(
                "HMF requires 1e-100 <= min_mass < max_mass <= 1e100 and halo analysis enabled");
        }
    } else if (r.hmf_bins != 0) {
        throw std::invalid_argument(
            "--hmf-bins requires the complete HMF mass range");
    }

    if (r.xi_min_radius.has_value() != r.xi_max_radius.has_value()) {
        throw std::invalid_argument(
            "--xi-min-radius and --xi-max-radius must be specified together");
    }
    if (r.xi_min_radius.has_value()) {
        if (r.xi_bins == 0
            || (r.xi_binning != "linear" && r.xi_binning != "logarithmic")) {
            throw std::invalid_argument(
                "2PCF requires explicit positive --xi-bins and --xi-binning linear|logarithmic");
        }
        if (*r.xi_min_radius < 0.0
            || *r.xi_max_radius <= *r.xi_min_radius || r.skip_halos) {
            throw std::invalid_argument(
                "2PCF requires 0 <= min_radius < max_radius and halo analysis enabled");
        }
        if (r.xi_binning == "logarithmic" && *r.xi_min_radius <= 0.0) {
            throw std::invalid_argument(
                "Logarithmic 2PCF binning requires min_radius > 0");
        }
    } else if (r.xi_bins != 0 || !r.xi_binning.empty()) {
        throw std::invalid_argument(
            "2PCF bin settings require the complete radius range");
    }

    if (r.write_bispectrum) {
        if (r.bispectrum_bins == 0
            || !r.bispectrum_max_k_fraction_nyquist.has_value()) {
            throw std::invalid_argument(
                "--bispectrum requires explicit bin count and Nyquist support fraction");
        }
        // An unpadded cubic FFT contraction closes wavevectors modulo the
        // mesh. Strictly sub-2/3-Nyquist support excludes wrapped triads.
        if (*r.bispectrum_max_k_fraction_nyquist <= 0.0
            || *r.bispectrum_max_k_fraction_nyquist >= 2.0 / 3.0) {
            throw std::invalid_argument(
                "--bispectrum-max-k-fraction-nyquist must be in (0,2/3) to exclude wrapped FFT triads");
        }
    } else if (r.bispectrum_bins != 0
               || r.bispectrum_max_k_fraction_nyquist.has_value()) {
        throw std::invalid_argument(
            "Bispectrum settings require --bispectrum");
    }

    const bool shape_requested = r.write_shapes || r.write_standard_so;
    const bool any_shape = r.shape_use_reduced_tensor.has_value()
        || r.shape_max_iterations != 0
        || r.shape_convergence_tolerance.has_value();
    if (shape_requested) {
        if (!r.shape_use_reduced_tensor.has_value()
            || r.shape_max_iterations == 0
            || !r.shape_convergence_tolerance.has_value()
            || *r.shape_convergence_tolerance <= 0.0) {
            throw std::invalid_argument(
                "Shape-producing analysis requires explicit --shape-tensor, --shape-max-iterations, and positive --shape-convergence-tolerance");
        }
    } else if (any_shape) {
        throw std::invalid_argument(
            "Shape estimator parameters require --write-shapes or --standard-so");
    }
    if (r.write_shapes && r.skip_halos) {
        throw std::invalid_argument(
            "--write-shapes cannot be combined with --skip-halos");
    }

    if (r.write_tidal_web) {
        if (!r.tidal_web_gaussian_smoothing_radius_Mpc_h.has_value()
            || *r.tidal_web_gaussian_smoothing_radius_Mpc_h < 0.0) {
            throw std::invalid_argument(
                "--tidal-web requires explicit finite non-negative --tidal-web-smoothing-radius-mpc-h; zero explicitly selects the unsmoothed mesh diagnostic");
        }
        if (!r.tidal_web_lambda_threshold.has_value()) {
            throw std::invalid_argument(
                "--tidal-web requires explicit finite --tidal-web-lambda-threshold");
        }
    } else if (r.tidal_web_gaussian_smoothing_radius_Mpc_h.has_value()
               || r.tidal_web_lambda_threshold.has_value()) {
        throw std::invalid_argument(
            "Tidal-web parameters require --tidal-web");
    }

    if (r.cross_snapshot.empty()) {
        if (r.cross_mesh != 0) {
            throw std::invalid_argument(
                "--cross-mesh requires --cross-snapshot");
        }
        if (r.write_cross_phase_space_summary) {
            throw std::invalid_argument(
                "--cross-phase-space-summary requires --cross-snapshot");
        }
    } else if (r.cross_mesh == 0) {
        throw std::invalid_argument(
            "--cross-snapshot requires explicit positive --cross-mesh; comparison discretization must not inherit --field-mesh implicitly");
    } else if (*r.field_max_k_fraction_nyquist * r.field_mesh
               > r.cross_mesh * (1.0 + 8.0 * std::numeric_limits<core::Real>::epsilon())) {
        // The fraction is rounded, so a product that should just reach the
        // cross mesh can exceed it by a few ulps.
        throw std::invalid_argument(
            "--cross-mesh cannot represent the primary field's physical k support; "
            "increase --cross-mesh or reduce --field-max-k-fraction-nyquist");
    }
    if (!r.progenitor_snapshot.empty() && r.skip_halos) {
        throw std::invalid_argument(
            "--progenitor-snapshot cannot be combined with --skip-halos");
    }
}

} // namespace

std::string analysis_request_usage() {
    return "Usage: hyowon_analyze <snapshot.hdf5> "
        "[--analysis-threads N] [--analysis-memory-budget-gib G] "
        "--output-directory DIR --field-mesh N --bins N "
        "--field-interlacing interlaced|single-grid "
        "--field-shot-noise raw|subtract-cic-aliased-poisson "
        "--field-max-k-fraction-nyquist F "
        "[--skip-halos | --fof-linking-length-b B --fof-min-particles N] "
        "[--standard-so --peak-density-k-neighbors N --deblended-min-particles N "
        "--peak-saddle-merge-ratio X] "
        "[--hmf-min-mass M_Msun_per_h --hmf-max-mass M_Msun_per_h --hmf-bins N] "
        "[--xi-min-radius R --xi-max-radius R --xi-bins N "
        "--xi-binning linear|logarithmic] "
        "[--bispectrum --bispectrum-bins N --bispectrum-max-k-fraction-nyquist F] "
        "[--progenitor-snapshot PATH] "
        "[--write-shapes] [--shape-tensor standard|reduced "
        "--shape-max-iterations N --shape-convergence-tolerance X] "
        "[--tidal-web --tidal-web-smoothing-radius-mpc-h R "
        "--tidal-web-lambda-threshold X] "
        "[--cross-snapshot PATH --cross-mesh N [--cross-phase-space-summary]]\n"
        "For cross comparisons: positional snapshot = candidate B; "
        "--cross-snapshot = reference A.";
}

AnalysisRequest parse_analysis_request(
    std::span<const std::string> arguments) {
    if (arguments.size() < 2) {
        throw std::invalid_argument(analysis_request_usage());
    }
    if (arguments[1].empty()) {
        throw std::invalid_argument("Analysis snapshot path must not be empty");
    }

    AnalysisRequest r;
    r.snapshot_path = arguments[1];
    std::unordered_set<std::string> seen;

    for (std::size_t i = 2; i < arguments.size(); ++i) {
        const std::string& option = arguments[i];
        if (!seen.insert(option).second) {
            throw std::invalid_argument("Duplicate option: " + option);
        }
        // Stores the value of the named option as it stands. The type of the member says how
        // the value is read; a bool member is a flag without a value.
        const auto store = [&](std::string_view name, auto& member) {
            if (option != name) return false;
            using Member = std::remove_reference_t<decltype(member)>;
            if constexpr (std::is_same_v<Member, bool>) {
                member = true;
            } else {
                const std::string& value = next_value(i, arguments, option);
                if constexpr (std::is_same_v<Member, int>
                              || std::is_same_v<Member, std::size_t>)
                    member = positive_integer<Member>(value, option);
                else if constexpr (std::is_same_v<Member, std::string>) member = value;
                else member = finite_real(value, option);
            }
            return true;
        };
        if (store("--analysis-threads", r.resource_policy.requested_threads)
            || store("--output-directory", r.output_directory)
            || store("--field-mesh", r.field_mesh)
            || store("--bins", r.bins)
            || store("--field-max-k-fraction-nyquist", r.field_max_k_fraction_nyquist)
            || store("--skip-halos", r.skip_halos)
            || store("--fof-linking-length-b", r.fof_linking_length_b)
            || store("--fof-min-particles", r.fof_min_particles)
            || store("--standard-so", r.write_standard_so)
            || store("--peak-density-k-neighbors", r.peak_density_k_neighbors)
            || store("--deblended-min-particles", r.deblended_min_particles)
            || store("--peak-saddle-merge-ratio", r.peak_saddle_merge_ratio)
            || store("--hmf-min-mass", r.hmf_min_mass)
            || store("--hmf-max-mass", r.hmf_max_mass)
            || store("--hmf-bins", r.hmf_bins)
            || store("--xi-min-radius", r.xi_min_radius)
            || store("--xi-max-radius", r.xi_max_radius)
            || store("--xi-bins", r.xi_bins)
            || store("--xi-binning", r.xi_binning)
            || store("--bispectrum", r.write_bispectrum)
            || store("--bispectrum-bins", r.bispectrum_bins)
            || store("--bispectrum-max-k-fraction-nyquist", r.bispectrum_max_k_fraction_nyquist)
            || store("--progenitor-snapshot", r.progenitor_snapshot)
            || store("--write-shapes", r.write_shapes)
            || store("--shape-max-iterations", r.shape_max_iterations)
            || store("--shape-convergence-tolerance", r.shape_convergence_tolerance)
            || store("--tidal-web", r.write_tidal_web)
            || store("--tidal-web-smoothing-radius-mpc-h",
                     r.tidal_web_gaussian_smoothing_radius_Mpc_h)
            || store("--tidal-web-lambda-threshold", r.tidal_web_lambda_threshold)
            || store("--cross-snapshot", r.cross_snapshot)
            || store("--cross-mesh", r.cross_mesh)
            || store("--cross-phase-space-summary", r.write_cross_phase_space_summary)) {
            continue;
        }
        if (option == "--analysis-memory-budget-gib") {
            r.resource_policy.memory_budget_gib =
                finite_real(next_value(i, arguments, option), option);
            if (r.resource_policy.memory_budget_gib <= 0.0) {
                throw std::invalid_argument(
                    "--analysis-memory-budget-gib must be positive");
            }
        } else if (option == "--field-interlacing") {
            const std::string& value = next_value(i, arguments, option);
            if (value == "interlaced") r.field_interlaced = true;
            else if (value == "single-grid") r.field_interlaced = false;
            else throw std::invalid_argument(
                "--field-interlacing must be interlaced or single-grid");
        } else if (option == "--field-shot-noise") {
            const std::string& value = next_value(i, arguments, option);
            if (value == "raw") {
                r.field_shot_noise_treatment = FieldShotNoiseTreatment::Raw;
            } else if (value == "subtract-cic-aliased-poisson") {
                r.field_shot_noise_treatment =
                    FieldShotNoiseTreatment::SubtractCICAliasedPoisson;
            } else {
                throw std::invalid_argument(
                    "--field-shot-noise must be raw or subtract-cic-aliased-poisson");
            }
        } else if (option == "--shape-tensor") {
            const std::string& value = next_value(i, arguments, option);
            if (value == "reduced") r.shape_use_reduced_tensor = true;
            else if (value == "standard") r.shape_use_reduced_tensor = false;
            else throw std::invalid_argument(
                "--shape-tensor must be standard or reduced");
        } else {
            throw std::invalid_argument("Unknown hyowon_analyze option: " + option);
        }
    }

    validate(r);
    return r;
}

} // namespace hyowon::analysis
