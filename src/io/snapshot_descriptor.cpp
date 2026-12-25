#include "hyowon/io/snapshot_descriptor.hpp"

#include "hyowon/config/simulation_parameters.hpp"
#include "hyowon/cosmology/flat_matter_lambda.hpp"
#include "hyowon/cosmology/units.hpp"
#include "hyowon/gravity/softening_kernel.hpp"
#include "hyowon/gravity/tree_multipole.hpp"
#include "hyowon/ic/particle_lattice_bandlimit.hpp"
#include "hyowon/io/content_hash.hpp"
#include "hyowon/io/hdf5_objects.hpp"
#include "hyowon/io/output_schema.hpp"
#include "hyowon/io/persisted_text_limits.hpp"
#include "hyowon/io/verified_snapshot_source.hpp"
#include "hyowon/math/decimal_real.hpp"

#include <hdf5.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace hyowon::io {
namespace {

// Relative difference of one number written with other digits or computed in
// another order.
constexpr double rounding = 64.0 * std::numeric_limits<double>::epsilon();

bool nearly_equal(double lhs, double rhs) {
    return std::isfinite(lhs) && std::isfinite(rhs)
        && std::abs(lhs - rhs) <= rounding * std::max(std::abs(lhs), std::abs(rhs));
}

std::string read_text(
    hid_t location,
    const std::string& name,
    std::size_t maximum_bytes,
    bool require_nonempty = false) {
    return read_string_attr(location, name, maximum_bytes, "Snapshot", require_nonempty);
}

[[noreturn]] void refuse_run_metadata(const std::string& what) {
    throw std::runtime_error("Snapshot RunMetadataJson " + what);
}

// The writer emits compact JSON: one flat object whose values are strings,
// scalars, arrays of these, and one array of flat records. The functions below
// find a field in that form; what is read from it is parsed strictly.

// One string, or one scalar that ends at the next delimiter; moves `at` past it.
std::string_view scan_value(std::string_view json, std::size_t& at) {
    const std::size_t start = at;
    if (at < json.size() && json[at] != '"') {
        at = std::min(json.find_first_of(",]}", at), json.size());
        if (at == start) refuse_run_metadata("has a missing value");
        return json.substr(start, at - start);
    }
    while (++at < json.size()) {
        if (json[at] == '"') return json.substr(start, ++at - start);
        if (json[at] == '\\') ++at;
    }
    refuse_run_metadata("ends inside a value");
}

// The name and the colon of one member. Names are unescaped and unique.
std::string_view scan_name(
    std::string_view json,
    std::size_t& at,
    std::vector<std::string_view>& names,
    std::size_t maximum) {
    if (at >= json.size() || json[at] != '"') refuse_run_metadata("has a malformed key");
    const auto token = scan_value(json, at);
    const auto name = token.substr(1, token.size() - 2);
    if (name.find('\\') != name.npos || names.size() >= maximum
        || std::find(names.begin(), names.end(), name) != names.end()) {
        refuse_run_metadata(
            "has an escaped, repeated or surplus key: " + quote_diagnostic_value(name));
    }
    names.push_back(name);
    if (at >= json.size() || json[at++] != ':') {
        refuse_run_metadata("key has no value delimiter: " + quote_diagnostic_value(name));
    }
    return name;
}

// After one item: false at `close` or at the end, otherwise moves past a comma
// that another item follows.
bool next_item(std::string_view json, std::size_t& at, char close) {
    if (at >= json.size() || json[at] == close) return false;
    if (json[at] != ',' || ++at >= json.size() || json[at] == close) {
        refuse_run_metadata("has an invalid delimiter");
    }
    return true;
}

// An array of strings and scalars, or of non-empty flat records.
void skip_array(std::string_view json, std::size_t& at, bool records) {
    if (++at < json.size() && json[at] == ']') {
        ++at;
        return;
    }
    do {
        if (!records) {
            scan_value(json, at);
            continue;
        }
        if (at >= json.size() || json[at++] != '{') {
            refuse_run_metadata("FFTW planning array requires object elements");
        }
        std::vector<std::string_view> names;
        do {
            scan_name(json, at, names, 64U);
            scan_value(json, at);
        } while (next_item(json, at, '}'));
        if (at++ >= json.size()) refuse_run_metadata("has an unterminated FFTW record");
    } while (next_item(json, at, ']'));
    if (at++ >= json.size()) refuse_run_metadata("has an unterminated array");
}

// The value token of a top-level field, or an empty view when it is absent.
std::string_view find_run_metadata_value(
    std::string_view json,
    std::string_view key) {
    if (json.size() < 2 || json.front() != '{' || json.back() != '}') {
        refuse_run_metadata("is not a compact top-level object");
    }
    json.remove_suffix(1);
    std::string_view found;
    std::vector<std::string_view> names;
    std::size_t at = 1;
    if (json.size() == 1) return found;
    do {
        const auto name = scan_name(json, at, names, 256U);
        const std::size_t start = at;
        if (at < json.size() && json[at] == '[') {
            skip_array(json, at, name == "fftw_planning_records");
        } else {
            scan_value(json, at);
        }
        if (name == key) found = json.substr(start, at - start);
    } while (next_item(json, at, '}'));
    if (at != json.size()) refuse_run_metadata("continues after its top-level object");
    return found;
}

std::string_view canonical_run_metadata_value(
    std::string_view json,
    std::string_view key) {
    const std::string_view value = find_run_metadata_value(json, key);
    if (value.empty()) {
        refuse_run_metadata("is missing required provenance field: " + std::string(key));
    }
    return value;
}

core::Real canonical_run_metadata_real(
    std::string_view json,
    std::string_view key) {
    const auto value = math::decimal_real(
        canonical_run_metadata_value(json, key));
    if (!value) {
        refuse_run_metadata("provenance field is not a finite real: " + std::string(key));
    }
    return *value;
}

template <typename Integer>
Integer canonical_run_metadata_integer(
    std::string_view json,
    std::string_view key) {
    const std::string_view token = canonical_run_metadata_value(json, key);
    Integer value = 0;
    const char* const end = token.data() + token.size();
    const auto parsed = std::from_chars(token.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end) {
        refuse_run_metadata(
            "provenance field is not an integer in range: " + std::string(key));
    }
    return value;
}

bool canonical_run_metadata_bool(
    std::string_view json,
    std::string_view key) {
    const std::string_view token = canonical_run_metadata_value(json, key);
    if (token != "true" && token != "false") {
        refuse_run_metadata("provenance field is not a boolean: " + std::string(key));
    }
    return token == "true";
}

std::optional<std::uint64_t> nullable_run_metadata_uint64(
    std::string_view json, std::string_view key) {
    // A null value is a record; a missing field means another format.
    if (canonical_run_metadata_value(json, key) == "null") return std::nullopt;
    return canonical_run_metadata_integer<std::uint64_t>(json, key);
}

std::string canonical_run_metadata_string(
    std::string_view json,
    std::string_view key) {
    const std::string_view token = canonical_run_metadata_value(json, key);
    if (token.front() != '"' || token.find('\\') != token.npos) {
        refuse_run_metadata(
            "provenance field is not a string without escapes: " + std::string(key));
    }
    return std::string(token.substr(1, token.size() - 2));
}

void require_positive(core::Real value, const char* label) {
    if (!(value > 0.0)) {
        throw std::runtime_error(std::string("Snapshot descriptor field is not positive: ") + label);
    }
}

void require_nonnegative(core::Real value, const char* label) {
    if (!(value >= 0.0)) {
        throw std::runtime_error(std::string("Snapshot descriptor field is negative: ") + label);
    }
}

[[noreturn]] void comparison_mismatch(
    const char* product,
    const char* field) {
    throw std::invalid_argument(
        std::string(product) + " snapshot match failed: " + field);
}

void require_equal(
    core::Real lhs,
    core::Real rhs,
    const char* product,
    const char* field) {
    if (!nearly_equal(lhs, rhs)) comparison_mismatch(product, field);
}

template <typename T>
void require_equal(
    const T& lhs,
    const T& rhs,
    const char* product,
    const char* field) {
    if (lhs != rhs) comparison_mismatch(product, field);
}

// The value of the "<prefix><value>" line of a fingerprint, which may have at
// most one.
std::optional<std::string_view> unique_record(
    std::string_view fingerprint,
    std::string_view prefix) {
    std::optional<std::string_view> record;
    while (!fingerprint.empty()) {
        const auto end = std::min(fingerprint.find('\n'), fingerprint.size());
        const auto line = fingerprint.substr(0, end);
        fingerprint.remove_prefix(std::min(end + 1, fingerprint.size()));
        if (!line.starts_with(prefix)) continue;
        if (record) {
            throw std::runtime_error(
                "Snapshot PhysicsFingerprint has a repeated record: "
                + std::string(prefix));
        }
        record = line.substr(prefix.size());
    }
    return record;
}

// Versions with a general background use the schema of this one and also record
// curvature, the equation of state of dark energy and radiation. Omega_m and
// Omega_Lambda can sum to one all the same: dark energy can evolve, and
// curvature can cancel radiation today.
void require_matter_and_lambda_only(
    std::string_view json,
    core::Real omega_lambda) {
    const auto differs = [&](std::string_view key, core::Real value) {
        return !find_run_metadata_value(json, key).empty()
            && canonical_run_metadata_real(json, key) != value;
    };
    const char* other = nullptr;
    if (differs("omega_k", 0.0)) {
        other = "curvature";
    } else if (!find_run_metadata_value(json, "radiation").empty()
               && canonical_run_metadata_string(json, "radiation") != "none") {
        other = "radiation";
    } else if (omega_lambda > 0.0 && (differs("w0", -1.0) || differs("wa", 0.0))) {
        other = "dark energy that is not a cosmological constant";
    }
    if (other) {
        throw std::runtime_error(
            std::string("Snapshot background has ") + other
            + "; this version supports only flat matter plus Lambda");
    }
}

// Whether the fingerprint records the force variant `name` as
// "<prefix><length>:<name>", or has no such record for the default (empty).
bool records_variant(
    std::string_view fingerprint,
    std::string_view prefix,
    std::string_view name) {
    const auto record = unique_record(fingerprint, prefix);
    if (name.empty()) return !record;
    return record == std::to_string(name.size()) + ":" + std::string(name);
}

// Only a TreePM producer has a compact softening kernel or a tree expansion
// other than the monopole, and writes it to both the fingerprint and the
// metadata. Anything else is refused rather than read as Plummer or monopole.
// This constrains the producer only; a later simulation may choose another
// kernel or solver for these initial conditions.
void require_snapshot_force_variants(
    std::string_view fingerprint,
    std::string_view json) {
    const auto tree_pm = [json] {
        return canonical_run_metadata_string(json, "solver") == "TreePM";
    };

    const auto kernel = gravity::parse_softening_kernel_composition(
        canonical_run_metadata_string(json, "treepm_short_range_composition"));
    if (!kernel) {
        throw std::runtime_error(
            "Snapshot RunMetadataJson treepm_short_range_composition is unsupported");
    }
    const bool compact = *kernel != gravity::SofteningKernel::Plummer;
    if (!records_variant(
            fingerprint, "gravity_softening_kernel=",
            compact ? gravity::softening_kernel_name(*kernel) : std::string_view{})
        || (compact && !tree_pm())) {
        throw std::runtime_error(
            "Snapshot softening kernel records are unsupported or disagree between "
            "PhysicsFingerprint, RunMetadataJson and the solver");
    }

    const auto value = find_run_metadata_value(json, "tree_multipole");
    const std::string_view second = gravity::TREE_MULTIPOLE_SECOND_MOMENT_NAME;
    if (!records_variant(
            fingerprint, "gravity_tree_multipole=",
            value.empty() ? std::string_view{} : second)
        || (!value.empty()
            && (value != '"' + std::string(second) + '"' || !tree_pm()))) {
        throw std::runtime_error(
            "Snapshot tree_multipole records are unsupported or disagree between "
            "PhysicsFingerprint, RunMetadataJson and the solver");
    }
}

// Whether a lies between the first and last epoch, within rounding.
bool epoch_within_run(core::Real a, core::Real z_start, core::Real z_final) {
    const core::Real a_start = 1.0 / (1.0 + z_start);
    const core::Real a_final = 1.0 / (1.0 + z_final);
    return (a >= a_start || nearly_equal(a, a_start))
        && (a <= a_final || nearly_equal(a, a_final));
}

} // namespace

SnapshotGenerationProvenance read_snapshot_generation_provenance(
    std::string_view run_metadata_json) {
    const auto text = [run_metadata_json](const char* key) {
        return canonical_run_metadata_string(run_metadata_json, key);
    };
    const auto count = [run_metadata_json](const char* key) {
        return canonical_run_metadata_integer<std::uint64_t>(run_metadata_json, key);
    };
    if (text("product_kind") != "run_metadata" || text("lineage") != "direct_simulation") {
        throw std::runtime_error(
            "Snapshot generator provenance requires direct simulation RunMetadataJson");
    }

    const std::string ic_mode = text("ic_mode");
    const std::string provenance_status = text("ic_provenance_status");
    const bool generation_parameters_applied = canonical_run_metadata_bool(
        run_metadata_json, "ic_generation_parameters_applied");

    SnapshotGenerationProvenance provenance;
    provenance.seed = count("seed");
    provenance.ic_mesh_per_dimension = count("ic_mesh_per_dimension");
    provenance.lpt_order = canonical_run_metadata_integer<int>(
        run_metadata_json, "lpt_order");
    provenance.power_spectrum_sha256 = text("power_spectrum_sha256");
    provenance.power_spectrum_redshift = canonical_run_metadata_real(
        run_metadata_json, "power_spectrum_redshift");
    provenance.power_spectrum_fidelity = text("power_spectrum_fidelity");
    provenance.ic_amplitude_mode = text("ic_amplitude_mode");
    provenance.ic_phase_pairing = text("ic_phase_pairing");
    provenance.ic_lattice_convention = text("ic_lattice_convention");
    provenance.ic_max_mode_per_axis = nullable_run_metadata_uint64(
        run_metadata_json, "ic_max_mode_per_axis");
    provenance.ic_effective_max_mode_per_axis = nullable_run_metadata_uint64(
        run_metadata_json, "ic_effective_max_mode_per_axis");

    if (ic_mode == "generate") {
        if (!generation_parameters_applied
            || provenance_status
                != "internal_generation_parameters_and_input_hash_applied") {
            throw std::runtime_error(
                "Generated snapshot RunMetadataJson has inconsistent IC provenance status");
        }
        provenance.available = true;
    } else if (ic_mode == "snapshot") {
        if (generation_parameters_applied) {
            throw std::runtime_error(
                "Snapshot-sourced RunMetadataJson cannot claim that it applied generator parameters");
        }
        if (provenance_status
            == "external_snapshot_bytes_verified_upstream_generation_provenance_inherited") {
            provenance.available = true;
        } else if (provenance_status
                       == "external_snapshot_bytes_verified_upstream_generation_not_verified"
                   || provenance_status
                       == "external_snapshot_source_provenance_not_verified_input_hash_unavailable") {
            provenance.available = false;
        } else {
            throw std::runtime_error(
                "Snapshot-sourced RunMetadataJson has unsupported IC provenance status");
        }
    } else {
        throw std::runtime_error(
            "Snapshot RunMetadataJson has unsupported IC mode");
    }

    if (provenance.available) {
        if ((provenance.lpt_order != 1 && provenance.lpt_order != 2)
            || provenance.ic_mesh_per_dimension == 0
            || (provenance.ic_amplitude_mode != "gaussian"
                && provenance.ic_amplitude_mode != "fixed")
            || (provenance.ic_phase_pairing != "independent"
                && provenance.ic_phase_pairing != "pair_a"
                && provenance.ic_phase_pairing != "pair_b")
            || provenance.ic_lattice_convention != "corner"
            || provenance.power_spectrum_fidelity != "precision_boltzmann"
            || provenance.power_spectrum_redshift <= -1.0
            || (!provenance.power_spectrum_sha256.empty()
                && !is_canonical_sha256(
                    provenance.power_spectrum_sha256))) {
            throw std::runtime_error(
                "Snapshot RunMetadataJson contains incomplete upstream generator provenance");
        }
    } else if (provenance.seed != 0
               || provenance.ic_mesh_per_dimension != 0
               || provenance.lpt_order != 0
               || !provenance.power_spectrum_sha256.empty()
               || provenance.power_spectrum_redshift != 0.0
               || !provenance.power_spectrum_fidelity.empty()
               || !provenance.ic_amplitude_mode.empty()
               || !provenance.ic_phase_pairing.empty()
               || !provenance.ic_lattice_convention.empty()) {
        throw std::runtime_error(
            "Snapshot RunMetadataJson exposes unverified generator coordinates");
    }
    const auto requested = provenance.ic_max_mode_per_axis;
    const auto effective = provenance.ic_effective_max_mode_per_axis;
    if (provenance.available && !effective) {
        throw std::runtime_error(
            "Snapshot verified generator provenance requires effective IC support");
    }
    if (requested && (!effective || *requested != *effective)) {
        throw std::runtime_error("Snapshot requested and effective IC support disagree");
    }
    if (effective) {
        const auto n = count("particles_per_dimension");
        if (!provenance.available || n == 0 || *effective == 0
            || *effective > (n - 1) / 2
            || (!requested && *effective != (n - 1) / 2)) {
            throw std::runtime_error("Snapshot IC support is inconsistent with its generator coordinates");
        }
    }
    return provenance;
}

void require_snapshot_initial_condition_match(
    const config::SimulationParameters& config,
    const SnapshotDescriptor& descriptor) {
    // Available provenance has effective support and fidelity
    // precision_boltzmann.
    const auto& origin = descriptor.generation_provenance;
    if (!origin.available || !is_canonical_sha256(origin.power_spectrum_sha256)) {
        throw std::runtime_error(
            "Snapshot IC requires retained precision_boltzmann generation "
            "provenance, effective Fourier support, and a canonical source power-spectrum SHA-256; "
            "regenerate it from documented input");
    }
    // The reader has checked that the count is particles_per_dimension^3.
    if (descriptor.particles_per_dimension != config.get_box().N) {
        throw std::runtime_error(
            "Snapshot IC descriptor particle population disagrees with configured N^3");
    }

    const auto& cosmology = config.get_cosmology();
    if (!nearly_equal(descriptor.box_size_Mpc_h, config.get_box().L)
        || !nearly_equal(descriptor.omega_m, cosmology.omega_m)
        || !nearly_equal(
            descriptor.omega_lambda, cosmology.omega_lambda)
        || !nearly_equal(descriptor.omega_b, cosmology.omega_b)
        || !nearly_equal(descriptor.hubble_param, cosmology.h)
        || !nearly_equal(descriptor.sigma8, cosmology.sigma8)
        || !nearly_equal(descriptor.spectral_index_ns, cosmology.n_s)) {
        throw std::runtime_error(
            "Snapshot IC descriptor disagrees with the configured box or cosmology");
    }

    if (descriptor.uniform_mass()) {
        require_total_mass(
            static_cast<core::Real>(descriptor.particle_count) * descriptor.uniform_particle_mass,
            cosmology.omega_m, config.get_box().L, config.get_box().N);
    }

    const core::Real expected_a = core::Real{1.0}
        / (core::Real{1.0} + config.get_time().z_start);
    if (!nearly_equal(descriptor.scale_factor, expected_a)) {
        const core::Real a = descriptor.scale_factor;
        std::ostringstream message;
        message.imbue(std::locale::classic());
        message << std::setprecision(17)
                << "Snapshot IC scale factor does not match configured "
                   "time.start_redshift: snapshot a = " << a
                << ", configured a = 1 / (1 + time.start_redshift) = " << expected_a
                << "; the snapshot epoch corresponds to time.start_redshift = "
                << (core::Real{1.0} / a - core::Real{1.0});
        throw std::runtime_error(message.str());
    }
}

SnapshotDescriptor read_snapshot_descriptor(
    const VerifiedSnapshotSource& source) {
    const hid_t file = source.hdf5_file_id();
    const auto header = open_group(file, schema::GROUP_HEADER);
    const auto parameters = open_group(file, schema::GROUP_PARAMETERS);
    const auto config = open_group(file, schema::GROUP_CONFIG);

    require_attr(
        config.get(), schema::ATTR_SOFTWARE_NAME, std::string(schema::VAL_SOFTWARE_NAME));
    require_attr(
        config.get(), schema::ATTR_SNAPSHOT_SCHEMA, std::string(schema::VAL_SNAPSHOT_SCHEMA));
    for (const auto& binding : schema::NATIVE_SNAPSHOT_SEMANTIC_BINDINGS) {
        require_attr(
            config.get(), std::string(binding.attribute), std::string(binding.value));
    }

    SnapshotDescriptor descriptor;
    descriptor.physics_fingerprint = read_text(
        config.get(), schema::ATTR_PHYSICS_FINGERPRINT,
        MAXIMUM_PERSISTED_PROVENANCE_TEXT_BYTES, true);
    descriptor.run_metadata_json = read_text(
        config.get(), schema::ATTR_RUN_METADATA_JSON,
        MAXIMUM_PERSISTED_PROVENANCE_TEXT_BYTES, true);
    const std::string_view json = descriptor.run_metadata_json;
    const auto recorded_real = [json](const char* key) {
        return canonical_run_metadata_real(json, key);
    };
    const auto recorded_count = [json](const char* key) {
        return canonical_run_metadata_integer<std::uint64_t>(json, key);
    };
    // For a fact that both an attribute and RunMetadataJson record.
    const auto require_recorded = [](bool same, const std::string& name) {
        if (!same) {
            throw std::runtime_error(
                "Snapshot attribute " + name + " disagrees with RunMetadataJson");
        }
    };

    descriptor.generation_provenance = read_snapshot_generation_provenance(json);
    const auto& origin = descriptor.generation_provenance;
    const bool generated = canonical_run_metadata_string(json, "ic_mode") == "generate";
    // Only a generating run records a requested IC support in its fingerprint.
    const auto requested = generated ? origin.ic_max_mode_per_axis : std::nullopt;
    const auto support = unique_record(
        descriptor.physics_fingerprint, "ic_max_mode_per_axis=");
    if (requested ? support != std::to_string(*requested) : support.has_value()) {
        throw std::runtime_error("Snapshot IC support metadata disagrees with PhysicsFingerprint");
    }
    require_snapshot_force_variants(descriptor.physics_fingerprint, json);

    const auto real = [&](const H5GroupHandle& group, const std::string& name, const char* key) {
        const double value = read_attr<double>(group.get(), name);
        require_recorded(value == recorded_real(key), name);
        return value;
    };
    const auto parameter_count = [&](const std::string& name, const char* key) {
        const std::uint64_t value = read_attr<std::uint32_t>(parameters.get(), name);
        require_recorded(value == recorded_count(key), name);
        return value;
    };
    descriptor.box_size_Mpc_h = real(header, schema::ATTR_BOX_SIZE, "box_size_Mpc_h");
    descriptor.omega_m = real(header, schema::ATTR_OMEGA0, "omega_m");
    descriptor.omega_lambda = real(header, schema::ATTR_OMEGA_LAMBDA, "omega_lambda");
    descriptor.hubble_param = real(header, schema::ATTR_HUBBLE_PARAM, "h");
    descriptor.particles_per_dimension = parameter_count(
        schema::ATTR_PARTICLES_PER_DIM, "particles_per_dimension");
    descriptor.pm_mesh_per_dimension = parameter_count(
        schema::ATTR_PM_MESH_PER_DIM, "pm_mesh_per_dimension");
    descriptor.softening_comoving_Mpc_h = real(
        parameters, schema::ATTR_SOFTENING_COMOVING, "softening_Mpc_h");
    descriptor.sigma8 = real(parameters, schema::ATTR_SIGMA8, "sigma8");
    descriptor.spectral_index_ns = real(parameters, schema::ATTR_N_S, "n_s");
    descriptor.omega_b = real(parameters, schema::ATTR_OMEGA_B, "omega_b");

    require_recorded(
        read_attr<std::uint64_t>(parameters.get(), schema::ATTR_SEED) == origin.seed,
        schema::ATTR_SEED);
    require_recorded(
        read_attr<std::uint32_t>(parameters.get(), schema::ATTR_IC_MESH_PER_DIM)
            == origin.ic_mesh_per_dimension,
        schema::ATTR_IC_MESH_PER_DIM);
    require_recorded(
        read_attr<std::int32_t>(parameters.get(), schema::ATTR_LPT_ORDER) == origin.lpt_order,
        schema::ATTR_LPT_ORDER);
    require_recorded(
        read_text(parameters.get(), schema::ATTR_IC_AMPLITUDE_MODE, 8U)
            == origin.ic_amplitude_mode,
        schema::ATTR_IC_AMPLITUDE_MODE);
    require_recorded(
        read_text(parameters.get(), schema::ATTR_IC_PHASE_PAIRING, 11U)
            == origin.ic_phase_pairing,
        schema::ATTR_IC_PHASE_PAIRING);
    require_recorded(
        read_text(
            parameters.get(), schema::ATTR_POWER_SPECTRUM_FIDELITY,
            schema::POWER_SPECTRUM_FIDELITY_MAX_BYTES)
            == origin.power_spectrum_fidelity,
        schema::ATTR_POWER_SPECTRUM_FIDELITY);

    using Counts = std::array<std::uint32_t, 6>;
    const auto count_this = read_attr<Counts>(header.get(), schema::ATTR_NUM_PART_THIS_FILE);
    const auto count_total = read_attr<Counts>(header.get(), schema::ATTR_NUM_PART_TOTAL);
    const auto mass_table = read_attr<std::array<double, 6>>(
        header.get(), schema::ATTR_MASS_TABLE);
    if (read_attr<std::int32_t>(header.get(), schema::ATTR_NUM_FILES) != 1) {
        throw std::runtime_error("Snapshot descriptor requires one complete native file");
    }
    for (std::size_t type = 0; type < count_this.size(); ++type) {
        if (count_this[type] != count_total[type]) {
            throw std::runtime_error("Snapshot particle count attributes disagree");
        }
        if (type != 1 && count_total[type] != 0) {
            throw std::runtime_error(
                "Snapshot descriptor supports only the effective collisionless PartType1 cb population");
        }
        if (!std::isfinite(mass_table[type]) || mass_table[type] < 0.0) {
            throw std::runtime_error("Snapshot mass table is invalid");
        }
    }
    descriptor.particle_count = count_total[1];
    descriptor.uniform_particle_mass = mass_table[1];

    const auto native_unit = [&](const std::string& name, double expected) {
        return nearly_equal(read_attr<double>(header.get(), name), expected);
    };
    if (!native_unit(schema::ATTR_UNIT_LENGTH_IN_CM, cosmology::units::UnitLength_in_cm)
        || !native_unit(schema::ATTR_UNIT_MASS_IN_G, cosmology::units::UnitMass_in_g)
        || !native_unit(
            schema::ATTR_UNIT_VELOCITY_IN_CM_PER_S,
            cosmology::units::UnitVelocity_in_cm_s)) {
        throw std::runtime_error("Snapshot descriptor unit system is not native");
    }

    descriptor.scale_factor = read_attr<double>(header.get(), schema::ATTR_TIME);
    require_positive(descriptor.scale_factor, "scale_factor");
    if (!nearly_equal(
            read_attr<double>(header.get(), schema::ATTR_REDSHIFT),
            core::Real{1.0} / descriptor.scale_factor - core::Real{1.0})) {
        throw std::runtime_error("Snapshot descriptor redshift disagrees with scale factor");
    }
    // The first and last step boundaries are 1/(1 + z_start) and
    // 1/(1 + z_final).
    const core::Real z_start = recorded_real("z_start");
    const core::Real z_final = recorded_real("z_final");
    if (!epoch_within_run(descriptor.scale_factor, z_start, z_final)) {
        throw std::runtime_error(
            "Snapshot Time lies outside the z_start to z_final range "
            "recorded in RunMetadataJson");
    }
    // A run writes its snapshots after its start.
    descriptor.unevolved_ic = generated
        && nearly_equal(descriptor.scale_factor, 1.0 / (1.0 + z_start));

    // The limits of the configuration hold for a snapshot too.
    if (!(descriptor.box_size_Mpc_h >= config::minimum_box_size
            && descriptor.box_size_Mpc_h <= config::maximum_box_size
            && descriptor.omega_m >= config::minimum_omega_m
            && z_start <= config::maximum_redshift
            && z_start > z_final && z_final >= 0.0)) {
        throw std::runtime_error(
            "Snapshot box size, Omega_m or a redshift lies outside the range of a run");
    }
    require_matter_and_lambda_only(json, descriptor.omega_lambda);
    if (!cosmology::has_flat_matter_lambda_closure(
            descriptor.omega_m,
            descriptor.omega_lambda)) {
        throw std::runtime_error(
            "Snapshot descriptor requires flat matter-plus-Lambda cosmology");
    }
    require_positive(descriptor.hubble_param, "hubble_param");
    // Zero for pure PM, which has no short-range softening.
    require_nonnegative(
        descriptor.softening_comoving_Mpc_h,
        "softening_comoving_Mpc_h");
    require_nonnegative(descriptor.sigma8, "sigma8");
    require_nonnegative(descriptor.omega_b, "omega_b");
    if (descriptor.omega_b > descriptor.omega_m) {
        throw std::runtime_error(
            "Snapshot descriptor omega_b must not exceed omega_m");
    }
    if (descriptor.particles_per_dimension == 0
        || descriptor.pm_mesh_per_dimension == 0) {
        throw std::runtime_error(
            "Snapshot descriptor particle and PM resolution fields must be positive");
    }
    // A mesh that is not a multiple of N is valid: only the generator of this
    // version samples the particles on the IC mesh itself.
    if (origin.lpt_order != 0
        && origin.ic_mesh_per_dimension < descriptor.particles_per_dimension) {
        throw std::runtime_error(
            "Generated-IC descriptor requires an IC mesh dimension of at least the particle dimension");
    }
    // LptOrder equals the recorded provenance, which for order 2 has effective support.
    if (origin.lpt_order == 2
        && !hyowon::ic::projected_2lpt_source_mesh_is_alias_free(
            origin.ic_mesh_per_dimension,
            *origin.ic_effective_max_mode_per_axis)) {
        throw std::runtime_error(
            "Generated projected 2LPT descriptor requires M > 3*K for its retained Fourier support");
    }
    // n^2 fits because the file stores n as uint32.
    const std::uint64_t n = descriptor.particles_per_dimension;
    if (descriptor.particle_count % n != 0 || descriptor.particle_count / n != n * n) {
        throw std::runtime_error("Snapshot descriptor particle count disagrees with N^3");
    }
    if (descriptor.uniform_mass()) {
        require_total_mass(
            static_cast<core::Real>(descriptor.particle_count) * descriptor.uniform_particle_mass,
            descriptor.omega_m, descriptor.box_size_Mpc_h, descriptor.particles_per_dimension);
    }

    descriptor.native_snapshot_object_sha256 = source.sha256();
    return descriptor;
}

void require_total_mass(
    core::Real total_mass, core::Real omega_m, core::Real box_size_Mpc_h,
    std::uint64_t particles_per_dimension) {
    const auto n = static_cast<core::Real>(particles_per_dimension);
    const core::Real expected = n * n * n
        * cosmology::units::particle_mass(omega_m, box_size_Mpc_h, particles_per_dimension);
    // The mass, Omega_m and each of the three factors L may differ by `rounding`.
    // A larger difference is a different cosmology or resolution.
    if (!(std::abs(total_mass - expected) <= 5 * rounding * expected)) {
        throw std::runtime_error(
            "The total particle mass does not match Omega_m and the box volume");
    }
}

void require_field_comparison_match(
    const SnapshotDescriptor& reference,
    const SnapshotDescriptor& candidate) {
    require_equal(
        reference.box_size_Mpc_h, candidate.box_size_Mpc_h,
        "Field cross-correlation", "box_size_Mpc_h");
}

void require_pair_link_match(
    const SnapshotDescriptor& earlier,
    const SnapshotDescriptor& later) {
    constexpr const char* product = "Stable-ID pair link";
    require_equal(
        earlier.physics_fingerprint, later.physics_fingerprint,
        product, "physics_fingerprint");
    require_equal(earlier.box_size_Mpc_h, later.box_size_Mpc_h, product, "box_size_Mpc_h");
    require_equal(earlier.particle_count, later.particle_count, product, "particle_count");
    require_equal(
        earlier.particles_per_dimension, later.particles_per_dimension,
        product, "particles_per_dimension");
    require_equal(earlier.uniform_mass(), later.uniform_mass(), product, "mass_representation");
    if (earlier.uniform_mass()) {
        require_equal(
            earlier.uniform_particle_mass, later.uniform_particle_mass,
            product, "uniform_particle_mass");
    }
    if (!(earlier.scale_factor < later.scale_factor)) {
        comparison_mismatch(product, "strict_temporal_order");
    }
}

} // namespace hyowon::io
