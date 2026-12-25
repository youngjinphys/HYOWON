#include "hyowon/ic/linear_power_spectrum.hpp"
#include "hyowon/ic/particle_lattice_bandlimit.hpp"
#include "hyowon/ic/spherical_tophat_window.hpp"
#include "hyowon/cosmology/cosmology_model.hpp"
#include "hyowon/io/diagnostic_text.hpp"
#include "hyowon/math/decimal_real.hpp"
#include "hyowon/math/deterministic_sum.hpp"
#include "hyowon/math/gauss_legendre.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hyowon {
namespace ic {

namespace {

using SemanticBindings = std::map<std::string, std::string>;

constexpr std::array<std::string_view, 15> required_semantic_keys{
    "k_unit",
    "power_unit",
    "redshift",
    "species",
    "gauge",
    "fidelity",
    "normalization",
    "normalization_value",
    "nonlinear",
    "massive_neutrino_sum_eV",
    "h",
    "omega_m",
    "omega_b",
    "omega_lambda",
    "n_s"};

// A table can also state these; without them it is for flat matter plus Lambda.
constexpr std::array<std::pair<std::string_view, core::Real>, 3> lambda_values{{
    {"omega_k", 0.0}, {"w0", -1.0}, {"wa", 0.0}}};

std::string trim_ascii(std::string value) {
    const auto first = std::find_if_not(
        value.begin(), value.end(), [](unsigned char byte) {
            return std::isspace(byte) != 0;
        });
    const auto last = std::find_if_not(
        value.rbegin(), value.rend(), [](unsigned char byte) {
            return std::isspace(byte) != 0;
        }).base();
    if (first >= last) return {};
    return std::string(first, last);
}

bool semantic_key(std::string_view key) {
    return std::find(
        required_semantic_keys.begin(),
        required_semantic_keys.end(),
        key) != required_semantic_keys.end()
        || std::any_of(lambda_values.begin(), lambda_values.end(),
            [key](const auto& optional) { return optional.first == key; });
}

void parse_semantic_comment(
    const std::string& line,
    std::size_t line_number,
    const std::string& filepath,
    bool data_started,
    SemanticBindings& bindings) {
    const auto marker = line.find('#');
    if (marker == std::string::npos) return;
    const std::string comment = trim_ascii(line.substr(marker + 1));
    const auto separator = comment.find('=');
    if (separator == std::string::npos) return;
    const std::string key = trim_ascii(comment.substr(0, separator));
    const std::string value = trim_ascii(comment.substr(separator + 1));
    if (!semantic_key(key)) return;

    if (value.empty()
        || std::any_of(value.begin(), value.end(), [](unsigned char byte) {
            return std::isspace(byte) != 0;
        })) {
        throw std::runtime_error(
            "Power-spectrum semantic binding '" + key
            + "' must contain one non-empty value at "
            + filepath + ":" + std::to_string(line_number));
    }
    if (data_started) {
        throw std::runtime_error(
            "Power-spectrum semantic binding appears after data at "
            + filepath + ":" + std::to_string(line_number));
    }
    if (!bindings.emplace(key, value).second) {
        throw std::runtime_error(
            "Duplicate power-spectrum semantic binding '" + key + "' at "
            + filepath + ":" + std::to_string(line_number));
    }
}

// validate_semantic_bindings has found every required key.
void require_semantic_value(
    const SemanticBindings& bindings,
    std::string_view key,
    std::string_view expected,
    const std::string& filepath) {
    const std::string& actual = bindings.at(std::string(key));
    if (actual != expected) {
        throw std::runtime_error(
            "Power-spectrum semantic binding '" + std::string(key)
            + "' is " + io::quote_diagnostic_value(actual)
            + " but expected '" + std::string(expected) + "' in " + filepath);
    }
}

void require_semantic_real(
    const SemanticBindings& bindings,
    std::string_view key,
    core::Real expected,
    const std::string& filepath) {
    const std::string& actual = bindings.at(std::string(key));
    if (math::decimal_real(actual) != expected) {
        std::ostringstream message;
        message << std::setprecision(17)
                << "Power-spectrum semantic binding '" << key
                << "' is " << io::quote_diagnostic_value(actual)
                << " but expected " << expected << " in " << filepath;
        throw std::runtime_error(message.str());
    }
}

void validate_semantic_bindings(
    const SemanticBindings& bindings,
    const config::SimulationParameters& config,
    const std::string& filepath) {
    for (const std::string_view key : required_semantic_keys) {
        if (!bindings.contains(std::string(key))) {
            throw std::runtime_error(
                "Power-spectrum semantic header is missing '" + std::string(key)
                + "' in " + filepath);
        }
    }
    require_semantic_value(bindings, "k_unit", "h/Mpc", filepath);
    require_semantic_value(
        bindings, "power_unit", "(Mpc/h)^3", filepath);
    require_semantic_value(
        bindings, "species", "cold_plus_baryon", filepath);
    require_semantic_value(
        bindings, "fidelity", config.get_ic().power_spectrum_fidelity, filepath);
    require_semantic_value(bindings, "gauge", "synchronous", filepath);
    require_semantic_value(bindings, "normalization", "sigma8_z0", filepath);

    const auto& cosmology = config.get_cosmology();
    require_semantic_real(
        bindings, "normalization_value", cosmology.sigma8, filepath);

    require_semantic_value(bindings, "nonlinear", "false", filepath);
    require_semantic_real(
        bindings, "massive_neutrino_sum_eV", 0.0, filepath);
    require_semantic_real(
        bindings,
        "redshift",
        config.get_ic().power_spectrum_redshift,
        filepath);
    require_semantic_real(bindings, "h", cosmology.h, filepath);
    require_semantic_real(bindings, "omega_m", cosmology.omega_m, filepath);
    require_semantic_real(bindings, "omega_b", cosmology.omega_b, filepath);
    require_semantic_real(
        bindings, "omega_lambda", cosmology.omega_lambda, filepath);
    require_semantic_real(bindings, "n_s", cosmology.n_s, filepath);
    for (const auto& [key, value] : lambda_values) {
        if (bindings.contains(std::string(key))) {
            require_semantic_real(bindings, key, value, filepath);
        }
    }
}

bool blank_or_comment(const std::string& line) {
    const auto first = std::find_if_not(
        line.begin(), line.end(), [](unsigned char value) {
            return std::isspace(value) != 0;
        });
    return first == line.end() || *first == '#';
}

// Tabulated k and P(k) lie between these limits, far from those of binary64 and far
// beyond any physical table.
constexpr core::Real smallest_table_value = 1e-60;
constexpr core::Real largest_table_value = 1e60;

// "k P(k)", with an optional comment behind.
std::pair<core::Real, core::Real> parse_power_row(
    const std::string& line,
    std::size_t line_number,
    const std::string& filepath) {
    std::istringstream fields(line.substr(0, line.find('#')));
    fields.imbue(std::locale::classic());
    std::vector<core::Real> values;
    for (std::string field; fields >> field;) {
        const auto value = math::decimal_real(field);
        if (!value || !(*value >= smallest_table_value && *value <= largest_table_value)) {
            values.clear();
            break;
        }
        values.push_back(*value);
    }
    if (values.size() != 2) {
        throw std::runtime_error(
            "A power-spectrum row must hold k and P(k), two decimal numbers between "
            "1e-60 and 1e60, at " + filepath + ":" + std::to_string(line_number));
    }
    return {values[0], values[1]};
}

template <typename Integrand>
long double sigma8_estimate(
    const Integrand& integrand, core::Real lower, core::Real upper) {
    return math::gauss_legendre(
        math::gauss_legendre_16, integrand, lower, upper, 1, "Power-spectrum sigma8");
}

// Add the integral over [lower, upper], whose unsplit estimate is `whole`.
// Bisect, left half first, until the split estimate meets the relative or
// declared-variance absolute stopping allowance.
template <typename Integrand>
void add_bisected_sigma8_integral(
    const Integrand& integrand,
    core::Real lower,
    core::Real upper,
    long double whole,
    long double absolute_tolerance,
    math::CompensatedSum& sum) {
    const core::Real midpoint = lower + core::Real{0.5} * (upper - lower);
    const long double left = sigma8_estimate(integrand, lower, midpoint);
    const long double right = sigma8_estimate(integrand, midpoint, upper);
    const long double refined = left + right;
    const long double relative_tolerance = std::sqrt(
        static_cast<long double>(std::numeric_limits<core::Real>::epsilon()));
    if (std::abs(refined - whole)
        <= std::max(relative_tolerance * std::max(refined, whole), absolute_tolerance)) {
        sum.add(refined);
        return;
    }
    add_bisected_sigma8_integral(integrand, lower, midpoint, left, absolute_tolerance, sum);
    add_bisected_sigma8_integral(integrand, midpoint, upper, right, absolute_tolerance, sum);
}

} // namespace

LinearPowerSpectrum::LinearPowerSpectrum(
    const config::SimulationParameters& config) {
    const std::string filepath = config.get_ic().power_spectrum_file;
    const core::Real table_z = config.get_ic().power_spectrum_redshift;
    const core::Real target_z = config.get_time().z_start;
    cosmology::CosmologyModel cosmo(config.get_cosmology());
    const core::Real d1_table = cosmo.D1(1.0 / (1.0 + table_z));
    const core::Real d1_target = cosmo.D1(1.0 / (1.0 + target_z));
    const core::Real scale_factor = std::pow(d1_target / d1_table, 2.0);

    std::istringstream in(*config.get_ic().power_spectrum_table);
    in.imbue(std::locale::classic());

    std::vector<core::Real> log_k;
    std::vector<core::Real> log_p;
    SemanticBindings semantic_bindings;
    std::string line;
    std::size_t line_number = 0;
    bool data_started = false;
    while (std::getline(in, line)) {
        ++line_number;
        if (blank_or_comment(line)) {
            parse_semantic_comment(
                line,
                line_number,
                filepath,
                data_started,
                semantic_bindings);
            continue;
        }
        data_started = true;
        const auto [k_value, power_value] =
            parse_power_row(line, line_number, filepath);
        if (log_k.empty()) {
            k_min_ = k_value;
        } else if (!(k_value - k_max_ >= 0x1p-26 * k_max_)) {
            // Between closer rows the rounding of P would decide the slope of the
            // spline.
            throw std::runtime_error(
                "Power-spectrum k must increase from row to row, by a relative 1.5e-8 or more, at "
                + filepath + ":" + std::to_string(line_number));
        }
        k_max_ = k_value;
        log_k.push_back(std::log(k_value));
        log_p.push_back(std::log(power_value * scale_factor));
    }

    validate_semantic_bindings(semantic_bindings, config, filepath);

    if (log_k.size() < 2) {
        throw std::runtime_error(
            "Power spectrum table must have at least 2 rows: " + filepath);
    }

    const core::Real k_fund = 2.0 * std::numbers::pi / config.get_box().L;
    const auto max_mode = static_cast<std::int64_t>(
        config.ic_effective_max_mode_per_axis());
    const core::Real k_required_max = represented_mode_wavenumber(
        max_mode, max_mode, max_mode, k_fund);
    if (k_fund < k_min_) {
        throw std::runtime_error(
            "Power spectrum table does not cover the fundamental box mode: " + filepath);
    }
    if (k_required_max > k_max_) {
        throw std::runtime_error(
            "Power spectrum table does not cover the full represented particle-lattice Fourier band: "
            + filepath);
    }

    log_spline_.build(log_k, log_p);

    constexpr core::Real r8_mpc_h = 8.0;

    const auto integrand_at = [&](core::Real log_k_value) {
        const core::Real k = std::exp(log_k_value);
        const core::Real p_start = std::exp(log_spline_.interpolate(log_k_value));
        const long double delta2 =
            static_cast<long double>(k) * k * k * p_start
            / (2.0L * std::numbers::pi_v<long double> * std::numbers::pi_v<long double>);
        const core::Real w =
            spherical_tophat_fourier_window(k * r8_mpc_h);
        return delta2 * w * w;
    };

    // Start from the spline knots, so that sparse tables cannot hide features
    // behind a global grid. Bisect each interval until the split and unsplit
    // GL16 estimates agree to sqrt(binary64 epsilon). Phase rounding at high k
    // can limit that relative test, so a local absolute difference on the scale
    // of the declared start-epoch variance also stops it. This is a stopping
    // heuristic, not a cumulative error bound.
    const core::Real declared_sigma8_z0 = config.get_cosmology().sigma8;
    const long double scaled_sigma =
        0x1p-26L * static_cast<long double>(declared_sigma8_z0) * d1_target;
    const long double absolute_tolerance = scaled_sigma * scaled_sigma;
    math::CompensatedSum integral;
    for (std::size_t knot = 1; knot < log_k.size(); ++knot) {
        const core::Real lower = log_k[knot - 1];
        const core::Real upper = log_k[knot];
        math::CompensatedSum interval;
        add_bisected_sigma8_integral(
            integrand_at, lower, upper,
            sigma8_estimate(integrand_at, lower, upper),
            absolute_tolerance, interval);
        integral.add(interval.value());
    }

    const auto represented_support_sigma8_z0 =
        static_cast<core::Real>(std::sqrt(integral.value()) / d1_target);
    normalization_diagnostics_ = {
        .declared_sigma8_z0 = declared_sigma8_z0,
        .represented_support_sigma8_z0 = represented_support_sigma8_z0,
        .represented_support_relative_difference =
            std::abs(represented_support_sigma8_z0 - declared_sigma8_z0) / declared_sigma8_z0,
        .support_k_min_h_Mpc = k_min_,
        .support_k_max_h_Mpc = k_max_};
}

core::Real LinearPowerSpectrum::evaluate(core::Real k) const {
    if (!(k >= k_min_ && k <= k_max_)) {
        throw std::out_of_range(
            "LinearPowerSpectrum query lies outside the tabulated support");
    }
    const core::Real result =
        std::exp(log_spline_.interpolate(std::log(k)));
    if (!std::isfinite(result) || result <= 0.0) {
        throw std::overflow_error(
            "Interpolated linear power is not finite and positive");
    }
    return result;
}

} // namespace ic
} // namespace hyowon
