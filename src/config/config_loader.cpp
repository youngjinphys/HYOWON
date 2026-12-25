#include "hyowon/config/config_loader.hpp"
#include "hyowon/io/content_hash.hpp"
#include "hyowon/math/decimal_real.hpp"

#include <toml++/toml.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <map>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

// A malformed file has undefined behaviour in the parser of toml++ 3.4.
static_assert(TOML_LIB_MAJOR == 3 && TOML_LIB_MINOR >= 5, "HYOWON needs toml++ 3.5 or a later 3.x");

namespace hyowon {
namespace config {

namespace {

enum class ConfigValueKind {
    Boolean,
    SignedInteger,
    UnsignedInteger,
    Real,
    String,
    RealArray,
};

struct ConfigKey {
    std::string_view section;
    std::string_view name;
    ConfigValueKind kind;
};

constexpr ConfigKey kConfigKeys[] = {
#define HYOWON_CONFIG_KEY(section, name, kind) {section, name, ConfigValueKind::kind},
#include "hyowon/config/config_keys.def"
#undef HYOWON_CONFIG_KEY
};

const ConfigKey* find_config_key(std::string_view section, std::string_view name) {
    const auto* const key = std::find_if(
        std::begin(kConfigKeys), std::end(kConfigKeys), [&](const ConfigKey& candidate) {
            return candidate.section == section && candidate.name == name;
        });
    return key == std::end(kConfigKeys) ? nullptr : key;
}

std::string source_suffix(const toml::node& node) {
    if (!node.source().begin) return " (from --set)";
    std::ostringstream out;
    out << " at " << node.source().begin;
    return out.str();
}

[[noreturn]] void throw_config_error(
    const std::string& message,
    const toml::node& node) {
    throw std::runtime_error(message + source_suffix(node));
}

void reject_unknown_keys(const toml::table& tbl) {
    for (const auto& [top_key, top_node] : tbl) {
        const std::string section_name(top_key.str());
        if (std::none_of(
                std::begin(kConfigKeys), std::end(kConfigKeys),
                [&](const ConfigKey& key) { return key.section == section_name; })) {
            throw_config_error(
                "Unknown or unsupported config section '" + section_name + "'",
                top_node);
        }
        const toml::table* section = top_node.as_table();
        if (!section) {
            throw_config_error(
                "Config section '" + section_name + "' must be a TOML table",
                top_node);
        }
        for (const auto& [key, node] : *section) {
            const std::string key_name(key.str());
            if (!find_config_key(section_name, key_name)) {
                throw_config_error(
                    "Unknown or unsupported config key '"
                        + section_name + "." + key_name + "'",
                    node);
            }
        }
    }
}

const toml::node* get_optional(
    const toml::table* table,
    std::string_view key) {
    return table ? table->get(std::string(key)) : nullptr;
}

// After reject_unknown_keys, which refuses a section that is not a table.
const toml::table& require_section(
    const toml::table& root,
    std::string_view section_name) {
    const toml::node* node = root.get(std::string(section_name));
    if (!node) {
        throw std::invalid_argument(
            "Scientific simulation configuration requires explicit ["
            + std::string(section_name) + "] section");
    }
    return *node->as_table();
}

const toml::node& require_key(
    const toml::table& section,
    std::string_view section_name,
    std::string_view key) {
    const toml::node* node = section.get(std::string(key));
    if (!node) {
        throw std::invalid_argument(
            "Scientific simulation configuration requires explicit key '"
            + std::string(section_name) + "." + std::string(key) + "'");
    }
    return *node;
}

void require_keys(
    const toml::table& section,
    std::string_view section_name,
    std::initializer_list<std::string_view> keys) {
    for (const std::string_view key : keys) {
        (void)require_key(section, section_name, key);
    }
}

void reject_key_if_present(
    const toml::table& section,
    std::string_view section_name,
    std::string_view key,
    std::string_view reason) {
    if (const toml::node* node = section.get(std::string(key))) {
        throw_config_error(
            "Config key '" + std::string(section_name) + "." + std::string(key)
                + "' " + std::string(reason),
            *node);
    }
}

// The readers use value_exact: the permissive value() would read `h = true` or
// `seed = true` as 1 and `deconvolve_cic = 1` as true.
[[noreturn]] void reject_value(
    std::string_view section_name,
    std::string_view key,
    std::string_view requirement,
    const toml::node& node) {
    throw_config_error(
        "Config key '" + std::string(section_name) + "." + std::string(key)
            + "' must " + std::string(requirement),
        node);
}

std::optional<core::Real> finite_number(const toml::node& node) {
    if (auto value = node.value_exact<core::Real>()) {
        return std::isfinite(*value) ? value : std::nullopt;
    }
    if (auto integer = node.value_exact<std::int64_t>()) {
        return static_cast<core::Real>(*integer);
    }
    return std::nullopt;
}

core::Real read_real(
    const toml::table* table,
    std::string_view section_name,
    std::string_view key,
    core::Real fallback) {
    const toml::node* node = get_optional(table, key);
    if (!node) return fallback;
    if (auto value = finite_number(*node)) return *value;
    reject_value(section_name, key, "be a finite number", *node);
}

std::uint64_t read_uint64(
    const toml::table* table,
    std::string_view section_name,
    std::string_view key,
    std::uint64_t fallback) {
    const toml::node* node = get_optional(table, key);
    if (!node) return fallback;
    const auto value = node->value_exact<std::int64_t>();
    if (!value) reject_value(section_name, key, "be an integer", *node);
    if (*value < 0) reject_value(section_name, key, "be non-negative", *node);
    return static_cast<std::uint64_t>(*value);
}

int read_int(
    const toml::table* table,
    std::string_view section_name,
    std::string_view key,
    int fallback) {
    const toml::node* node = get_optional(table, key);
    if (!node) return fallback;
    const auto value = node->value_exact<std::int64_t>();
    if (!value) reject_value(section_name, key, "be an integer", *node);
    if (!std::in_range<int>(*value)) {
        reject_value(section_name, key, "fit the supported int range", *node);
    }
    return static_cast<int>(*value);
}

bool read_bool(
    const toml::table* table,
    std::string_view section_name,
    std::string_view key,
    bool fallback) {
    const toml::node* node = get_optional(table, key);
    if (!node) return fallback;
    if (auto value = node->value_exact<bool>()) return *value;
    reject_value(section_name, key, "be a boolean", *node);
}

std::string read_string(
    const toml::table* table,
    std::string_view section_name,
    std::string_view key,
    std::string fallback) {
    const toml::node* node = get_optional(table, key);
    if (!node) return fallback;
    const auto value = node->value_exact<std::string>();
    if (!value) reject_value(section_name, key, "be a string", *node);
    if (value->find('\0') != std::string::npos) {
        reject_value(section_name, key, "be a NUL-free string", *node);
    }
    return *value;
}

ScratchMode read_scratch_mode(const toml::table* memory, std::string_view key) {
    const toml::node* node = get_optional(memory, key);
    if (!node) return ScratchMode::Memory;
    const auto mode = parse_scratch_mode(read_string(memory, "memory", key, ""));
    if (!mode) reject_value("memory", key, "be memory or disk", *node);
    return *mode;
}

void require_explicit_scientific_configuration(const toml::table& root) {
    const toml::table& cosmology = require_section(root, "cosmology");
    require_keys(
        cosmology,
        "cosmology",
        {"h", "omega_m", "omega_lambda", "omega_b", "sigma8", "n_s"});

    const toml::table& box = require_section(root, "box");
    require_keys(
        box,
        "box",
        {"comoving_size_Mpc_h", "particles_per_dimension", "pm_mesh_per_dimension"});

    const toml::table& gravity = require_section(root, "gravity");
    require_keys(gravity, "gravity", {"solver"});
    const std::string solver = read_string(&gravity, "gravity", "solver", "");
    if (solver == "PM") {
        require_keys(gravity, "gravity", {"deconvolve_cic"});
    } else if (solver == "TreePM") {
        require_keys(
            gravity,
            "gravity",
            {"softening_comoving_Mpc_h", "theta", "split_scale_cells", "cutoff_multiplier"});
    }

    const toml::table& time = require_section(root, "time");
    require_keys(
        time,
        "time",
        {"start_redshift", "final_redshift", "delta_ln_a"});

    const toml::table& ic = require_section(root, "ic");
    require_keys(ic, "ic", {"mode"});
    const std::string ic_mode = read_string(&ic, "ic", "mode", "");
    if (ic_mode == "generate") {
        require_keys(
            ic,
            "ic",
            {"lpt_order", "seed", "mesh_per_dimension", "power_spectrum_file",
             "power_spectrum_redshift", "power_spectrum_fidelity", "amplitude_mode",
             "phase_pairing"});
        reject_key_if_present(
            ic, "ic", "snapshot_file", "is valid only for ic.mode='snapshot'");
        reject_key_if_present(
            ic, "ic", "expected_snapshot_sha256", "is valid only for ic.mode='snapshot'");
    } else if (ic_mode == "snapshot") {
        require_keys(ic, "ic", {"snapshot_file"});
        for (const std::string_view key : {
                 "lpt_order", "seed", "mesh_per_dimension", "power_spectrum_file",
                 "power_spectrum_redshift", "power_spectrum_fidelity", "amplitude_mode",
                 "phase_pairing", "max_mode_per_axis"}) {
            reject_key_if_present(
                ic, "ic", key, "is a generated-IC parameter and must not be supplied for ic.mode='snapshot'");
        }
    }

    const toml::table& output = require_section(root, "output");
    (void)require_key(output, "output", "snapshot_scale_factors");
}

[[noreturn]] void throw_override_value_error(
    const std::string& dotted_key,
    const std::string& expected) {
    throw std::runtime_error(
        "Override '" + dotted_key + "' requires " + expected);
}

// A decimal integer in TOML's signed domain: digits, after a sign or none.
std::int64_t parse_integer_override(
    const std::string& dotted_key,
    const std::string& raw) {
    const char* begin = raw.data();
    const char* const end = begin + raw.size();
    if (raw.size() > 1 && raw[0] == '+' && raw[1] != '-') ++begin;
    std::int64_t value = 0;
    const auto [stop, error] = std::from_chars(begin, end, value);
    if (error != std::errc{} || stop != end) {
        throw_override_value_error(dotted_key, "an integer");
    }
    return value;
}

core::Real parse_real_override(
    const std::string& dotted_key,
    const std::string& raw) {
    if (auto value = math::decimal_real(raw)) return *value;
    throw_override_value_error(dotted_key, "a finite real number");
}

void insert_override_value(
    toml::table& table,
    const std::string& key,
    const std::string& dotted_key,
    const std::string& raw_value,
    ConfigValueKind kind) {
    switch (kind) {
        case ConfigValueKind::Boolean:
            if (raw_value == "true" || raw_value == "false") {
                table.insert_or_assign(key, raw_value == "true");
                return;
            }
            throw_override_value_error(dotted_key, "true or false");
        case ConfigValueKind::SignedInteger:
        case ConfigValueKind::UnsignedInteger:
            table.insert_or_assign(
                key, parse_integer_override(dotted_key, raw_value));
            return;
        case ConfigValueKind::Real:
            table.insert_or_assign(
                key, parse_real_override(dotted_key, raw_value));
            return;
        case ConfigValueKind::String:
            table.insert_or_assign(key, raw_value);
            return;
        case ConfigValueKind::RealArray:
            break;  // apply_overrides refuses arrays
    }
    throw std::logic_error("Unhandled ConfigValueKind");
}

using OverrideRecords = std::map<std::string, std::pair<std::string, std::string>>;

const char* override_kind_name(ConfigValueKind kind) {
    switch (kind) {
        case ConfigValueKind::Boolean: return "boolean";
        case ConfigValueKind::SignedInteger: return "signed_integer";
        case ConfigValueKind::UnsignedInteger: return "unsigned_integer";
        case ConfigValueKind::Real: return "real";
        case ConfigValueKind::String: return "string";
        case ConfigValueKind::RealArray: return "real_array";
    }
    throw std::logic_error("Unhandled ConfigValueKind");
}

// After reject_unknown_keys.
OverrideRecords apply_overrides(
    toml::table& tbl,
    std::span<const std::string> overrides) {
    OverrideRecords records;
    for (const std::string& kv : overrides) {
        const auto pos = kv.find('=');
        const std::string dotted_key = kv.substr(0, pos);
        const auto dot_pos = dotted_key.find('.');
        if (pos == std::string::npos || dot_pos == std::string::npos) {
            throw std::runtime_error(
                "Overrides must use --set section.key=value");
        }
        const std::string raw_value = kv.substr(pos + 1);
        const std::string group = dotted_key.substr(0, dot_pos);
        const std::string subkey = dotted_key.substr(dot_pos + 1);
        const ConfigKey* spec = find_config_key(group, subkey);
        if (!spec) {
            throw std::runtime_error(
                "Unknown override key '" + dotted_key + "'");
        }
        if (spec->kind == ConfigValueKind::RealArray) {
            throw std::runtime_error(
                "Override '" + dotted_key
                + "' is not scalar and cannot be changed by --set");
        }
        if (!records.emplace(dotted_key, std::make_pair(
                override_kind_name(spec->kind), raw_value)).second) {
            throw std::invalid_argument("Duplicate override key '" + dotted_key + "'");
        }

        insert_override_value(
            *tbl.emplace<toml::table>(group).first->second.as_table(),
            subkey,
            dotted_key,
            raw_value,
            spec->kind);
    }
    return records;
}

SimulationParameters build_parameters(
    toml::table tbl) {
    require_explicit_scientific_configuration(tbl);

    CosmologyParams c;
    BoxParams b;
    GravityParams g;
    TimeParams t;
    ICParams i;
    OutputParams o;
    ValidationParams v;
    RuntimeParams r;
    MemoryPolicyParams m;

    if (auto cosmo = tbl["cosmology"].as_table()) {
        c.h = read_real(cosmo, "cosmology", "h", c.h);
        c.omega_m = read_real(cosmo, "cosmology", "omega_m", c.omega_m);
        c.omega_lambda = read_real(
            cosmo, "cosmology", "omega_lambda", c.omega_lambda);
        c.omega_b = read_real(cosmo, "cosmology", "omega_b", c.omega_b);
        c.sigma8 = read_real(cosmo, "cosmology", "sigma8", c.sigma8);
        c.n_s = read_real(cosmo, "cosmology", "n_s", c.n_s);
    }

    if (auto box = tbl["box"].as_table()) {
        b.L = read_real(box, "box", "comoving_size_Mpc_h", b.L);
        b.N = read_uint64(box, "box", "particles_per_dimension", b.N);
        b.N_mesh = read_uint64(
            box, "box", "pm_mesh_per_dimension", b.N_mesh);
    }

    if (auto gravity = tbl["gravity"].as_table()) {
        g.solver = read_string(gravity, "gravity", "solver", g.solver);
        if (g.solver == "PM") {
            for (const std::string_view key : {
                     "softening_comoving_Mpc_h",
                     "softening_kernel",
                     "theta",
                     "tree_multipole",
                     "split_scale_cells",
                     "cutoff_multiplier"}) {
                reject_key_if_present(*gravity, "gravity", key, "is valid only for TreePM");
            }
        }
        g.eps = read_real(
            gravity, "gravity", "softening_comoving_Mpc_h", g.eps);
        if (const auto* node = get_optional(gravity, "softening_kernel")) {
            const auto parsed = gravity::parse_softening_kernel(
                read_string(gravity, "gravity", "softening_kernel", ""));
            if (!parsed) {
                throw_config_error("gravity.softening_kernel must be one of: "
                    + std::string(gravity::SOFTENING_KERNEL_NAMES), *node);
            }
            g.softening_kernel = *parsed;
        }
        g.theta = read_real(gravity, "gravity", "theta", g.theta);
        if (const auto* node = get_optional(gravity, "tree_multipole")) {
            const auto parsed = gravity::parse_tree_multipole(
                read_string(gravity, "gravity", "tree_multipole", ""));
            if (!parsed) {
                throw_config_error("gravity.tree_multipole must be one of: "
                    + std::string(gravity::TREE_MULTIPOLE_NAMES), *node);
            }
            g.tree_multipole = *parsed;
        }
        g.split_scale_cells = read_real(
            gravity, "gravity", "split_scale_cells", g.split_scale_cells);
        g.cutoff_multiplier = read_real(
            gravity, "gravity", "cutoff_multiplier", g.cutoff_multiplier);
        if (g.solver == "TreePM") {
            if (!read_bool(gravity, "gravity", "deconvolve_cic", true)) {
                throw_config_error(
                    "Config key 'gravity.deconvolve_cic' cannot be false for TreePM; its mesh force compensates both CIC deposition and CIC force interpolation",
                    *get_optional(gravity, "deconvolve_cic"));
            }
            g.deconvolve_cic = true;
            reject_key_if_present(
                *gravity, "gravity", "allow_amplified_lattice_images", "is valid only for PM");
        } else {
            g.deconvolve_cic = read_bool(
                gravity,
                "gravity",
                "deconvolve_cic",
                false);
            g.allow_amplified_lattice_images = read_bool(
                gravity,
                "gravity",
                "allow_amplified_lattice_images",
                g.allow_amplified_lattice_images);
        }
    }

    if (auto time = tbl["time"].as_table()) {
        t.z_start = read_real(time, "time", "start_redshift", t.z_start);
        t.z_final = read_real(time, "time", "final_redshift", t.z_final);
        t.delta_ln_a = read_real(time, "time", "delta_ln_a", t.delta_ln_a);
        t.step_policy = read_string(
            time, "time", "step_policy", t.step_policy);
    }

    if (auto ic = tbl["ic"].as_table()) {
        i.mode = read_string(ic, "ic", "mode", i.mode);
        if (i.mode == "generate") {
            i.lpt_order = read_int(ic, "ic", "lpt_order", i.lpt_order);
            i.seed = read_uint64(ic, "ic", "seed", i.seed);
            i.mesh_per_dimension = read_uint64(
                ic, "ic", "mesh_per_dimension", i.mesh_per_dimension);
            if (ic->contains("max_mode_per_axis")) {
                i.max_mode_per_axis = read_uint64(ic, "ic", "max_mode_per_axis", 0);
            }
            i.power_spectrum_file = read_string(
                ic, "ic", "power_spectrum_file", i.power_spectrum_file);
            i.power_spectrum_redshift = read_real(
                ic, "ic", "power_spectrum_redshift", i.power_spectrum_redshift);
            i.power_spectrum_fidelity = read_string(
                ic, "ic", "power_spectrum_fidelity", i.power_spectrum_fidelity);
            i.amplitude_mode = read_string(
                ic, "ic", "amplitude_mode", i.amplitude_mode);
            i.phase_pairing = read_string(
                ic, "ic", "phase_pairing", i.phase_pairing);
        } else if (i.mode == "snapshot") {
            i.snapshot_file = read_string(
                ic, "ic", "snapshot_file", i.snapshot_file);
            i.expected_snapshot_sha256 = read_string(
                ic, "ic", "expected_snapshot_sha256", i.expected_snapshot_sha256);
        }
    }

    if (!i.expected_snapshot_sha256.empty()
        && !io::is_canonical_sha256(i.expected_snapshot_sha256)) {
        throw std::invalid_argument(
            "ic.expected_snapshot_sha256 must contain exactly 64 lowercase hexadecimal characters");
    }
    // Only the syntax of the path is checked here. Under MPI rank 0 alone opens
    // the snapshot, so the other ranks need not have the file.
    if (i.mode == "snapshot" && i.snapshot_file.empty()) {
        throw std::invalid_argument("ic.snapshot_file must not be empty");
    }

    if (auto output = tbl["output"].as_table()) {
        const toml::node& targets = *output->get("snapshot_scale_factors");
        if (!targets.is_array()) {
            reject_value("output", "snapshot_scale_factors", "be an array", targets);
        }
        for (const auto& elem : *targets.as_array()) {
            const auto value = finite_number(elem);
            if (!value) {
                reject_value("output", "snapshot_scale_factors",
                             "contain only finite numbers", elem);
            }
            o.snapshot_scale_factors.push_back(*value);
        }

        o.format = read_string(output, "output", "format", o.format);
        o.restart_cadence_steps = read_uint64(
            output,
            "output",
            "restart_cadence_steps",
            o.restart_cadence_steps);
        o.root_directory = read_string(
            output, "output", "root_directory", o.root_directory);
        o.run_label = read_string(
            output, "output", "run_label", o.run_label);
        o.timestamped_run_directory = read_bool(
            output,
            "output",
            "timestamped_run_directory",
            o.timestamped_run_directory);
        o.snapshot_batch_particles = read_uint64(
            output,
            "output",
            "snapshot_batch_particles",
            o.snapshot_batch_particles);
    }

    if (auto diagnostics = tbl["diagnostics"].as_table()) {
        v.write_diagnostics = read_bool(
            diagnostics,
            "diagnostics",
            "write_diagnostics",
            v.write_diagnostics);
        v.cadence_steps = read_uint64(
            diagnostics, "diagnostics", "cadence_steps", v.cadence_steps);
    }

    if (auto runtime = tbl["runtime"].as_table()) {
        r.num_threads = read_uint64(
            runtime, "runtime", "num_threads", r.num_threads);
        r.mpi_enabled = read_bool(
            runtime, "runtime", "mpi_enabled", r.mpi_enabled);
    }

    if (auto memory = tbl["memory"].as_table()) {
        m.ic_scratch_mode = read_scratch_mode(memory, "ic_scratch_mode");
        m.evolution_scratch_mode =
            read_scratch_mode(memory, "evolution_scratch_mode");
        m.scratch_directory = read_string(
            memory, "memory", "scratch_directory", m.scratch_directory);
        m.low_memory_checkpoints = read_bool(
            memory, "memory", "low_memory_checkpoints", false);
    }

    return SimulationParameters(c, b, g, t, i, o, r, v, m);
}

} // namespace

SimulationParameters ConfigLoader::load_with_identity(
    const std::string& filepath,
    std::span<const std::string> overrides) {
    const std::string bytes = io::read_regular_file(filepath, "Configuration");

    toml::table tbl;
    try {
        tbl = toml::parse(bytes, filepath);
    } catch (const toml::parse_error& err) {
        std::ostringstream message;
        message << "Failed to parse config file: " << filepath << ": "
                << err.description() << " at " << err.source().begin;
        throw std::runtime_error(message.str());
    }

    reject_unknown_keys(tbl);
    const auto applied = apply_overrides(tbl, overrides);
    auto parameters = build_parameters(std::move(tbl));
    parameters.config_file_sha256_ = io::sha256_text(bytes);
    std::string identity;
    const auto frame = [&identity](std::string_view value) {
        identity += std::to_string(value.size());
        identity += ':';
        identity.append(value.data(), value.size());
    };
    frame("hyowon-effective-config-v1");
    frame(parameters.config_file_sha256_);
    for (const auto& [key, record] : applied) {
        frame(key);
        frame(record.first);
        frame(record.second);
    }
    parameters.effective_config_sha256_ = io::sha256_text(identity);
    return parameters;
}

} // namespace config
} // namespace hyowon
