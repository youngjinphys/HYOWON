#include "hyowon/config/simulation_parameters.hpp"
#include "hyowon/cosmology/flat_matter_lambda.hpp"
#include "hyowon/cosmology/units.hpp"
#include "hyowon/ic/particle_lattice_bandlimit.hpp"
#include "hyowon/io/content_hash.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace hyowon {
namespace config {

namespace {

std::string lower_ascii(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

} // namespace

std::string_view scratch_mode_name(ScratchMode mode) noexcept {
    switch (mode) {
        case ScratchMode::Memory: return "memory";
        case ScratchMode::Disk: return "disk";
    }
    return "unknown";
}

std::optional<ScratchMode> parse_scratch_mode(std::string value) {
    value = lower_ascii(std::move(value));
    if (value == "memory") return ScratchMode::Memory;
    if (value == "disk") return ScratchMode::Disk;
    return std::nullopt;
}

SimulationParameters::SimulationParameters(
    CosmologyParams c,
    BoxParams b,
    GravityParams g,
    TimeParams t,
    ICParams i,
    OutputParams o,
    RuntimeParams r,
    ValidationParams v,
    MemoryPolicyParams m)
    : cosmo(std::move(c)), box(std::move(b)), gravity(std::move(g)),
      time(std::move(t)), ic(std::move(i)), output(std::move(o)),
      validation(std::move(v)), runtime(std::move(r)),
      memory_policy(std::move(m)) {
    if (ic.mode == "generate") {
        ic.power_spectrum_table = std::make_shared<const std::string>(
            io::read_regular_file(ic.power_spectrum_file, "ic.power_spectrum_file"));
        ic.power_spectrum_sha256 = io::sha256_text(*ic.power_spectrum_table);
    }
    validate_and_derive();
}

void SimulationParameters::validate_cosmology() {
    if (cosmo.h <= 0.0 || cosmo.omega_m < minimum_omega_m || cosmo.omega_lambda < 0.0) {
        throw std::invalid_argument(
            "h must be positive, omega_m at least 1e-9 and omega_lambda non-negative");
    }
    if (cosmo.omega_b < 0.0 || cosmo.omega_b > cosmo.omega_m) {
        throw std::invalid_argument("omega_b must lie in [0, omega_m]");
    }
    if (cosmo.sigma8 < 0.0) {
        throw std::invalid_argument("sigma8 must be non-negative");
    }
    if (!cosmology::has_flat_matter_lambda_closure(
            cosmo.omega_m,
            cosmo.omega_lambda)) {
        throw std::invalid_argument(
            "Flat LambdaCDM is required: omega_m + omega_lambda must equal 1.0");
    }
}

void SimulationParameters::resolve_and_validate_resolution() {
    if (!(box.L >= minimum_box_size && box.L <= maximum_box_size)) {
        throw std::invalid_argument(
            "box.comoving_size_Mpc_h must lie between 1e-9 and 1e9 Mpc/h");
    }
    if (box.N == 0 || box.N_mesh == 0) {
        throw std::invalid_argument("Particle and mesh dimensions must be positive");
    }
    // On a periodic mesh of one or two nodes every mode is the zero or the
    // Nyquist mode, so the centred-difference and the real spectral gradient
    // vanish: pure PM would evolve without gravity and TreePM with its
    // short-range part only.
    if (box.N_mesh < 3) {
        throw std::invalid_argument(
            "box.pm_mesh_per_dimension must be at least 3: a periodic mesh of "
            "one or two nodes has no non-zero gradient mode, so the PM force "
            "vanishes identically");
    }
    if (box.N > std::numeric_limits<std::uint32_t>::max() / box.N / box.N) {
        throw std::overflow_error(
            "Configured particle population N^3 exceeds the uint32 count range of the mandatory native snapshot format");
    }
    derived_num_particles = box.N * box.N * box.N;

    if (ic.mode == "generate") {
        if (ic.mesh_per_dimension != 0) {
            derived_ic_mesh = ic.mesh_per_dimension;
        } else if (ic.lpt_order == 2
                   && !hyowon::ic::projected_2lpt_source_mesh_is_alias_free(
                       box.N, ic_effective_max_mode_per_axis())) {
            derived_ic_mesh = 2 * box.N;
        } else {
            derived_ic_mesh = box.N;
        }
    } else if (ic.mode != "snapshot") {
        throw std::invalid_argument("ic.mode must be 'generate' or 'snapshot'");
    }

    const auto max_int_dimension = static_cast<std::uint64_t>(
        std::numeric_limits<int>::max());
    if (box.N_mesh > max_int_dimension || derived_ic_mesh > max_int_dimension) {
        throw std::overflow_error(
            "Particle, evolution mesh, and IC mesh dimensions must fit the int-based FFT and mesh APIs");
    }
}

void SimulationParameters::validate_time() const {
    if (time.z_start > maximum_redshift) {
        throw std::invalid_argument("time.start_redshift must not exceed 1e9");
    }
    if (time.z_final < 0.0) {
        throw std::invalid_argument(
            "time.final_redshift must not be negative: a run ends at a = 1 at the latest");
    }
    if (time.z_start <= time.z_final) {
        throw std::invalid_argument("time.start_redshift must be greater than time.final_redshift");
    }
    if (time.delta_ln_a <= 0.0) {
        throw std::invalid_argument("time.delta_ln_a must be positive");
    }
    if (time.step_policy != "global") {
        throw std::invalid_argument("time.step_policy must be \"global\"");
    }
}

void SimulationParameters::validate_gravity() {
    if (gravity.solver == "PM") {
        derived_solver_kind = SolverKind::PM;
        gravity.eps = 0.0;
        gravity.softening_kernel = gravity::SofteningKernel::Plummer;
        gravity.theta = 0.0;
        gravity.tree_multipole = gravity::TreeMultipole::Monopole;
        gravity.split_scale_cells = 0.0;
        gravity.cutoff_multiplier = 0.0;
    } else if (gravity.solver == "TreePM") {
        derived_solver_kind = SolverKind::TreePM;
        if (!(gravity.eps >= 1e-9 * box.L && gravity.eps <= box.L)) {
            throw std::invalid_argument(
                "TreePM softening_comoving_Mpc_h must be at least 1e-9 of the box and "
                "not larger than the box");
        }
        // The kernel changes the force at every separation the softening reaches,
        // so no value is assumed.
        if (!gravity.softening_kernel.has_value()) {
            throw std::invalid_argument(
                "solver = \"TreePM\" requires gravity.softening_kernel: \"wendland_c2\" "
                "(recommended), \"cubic_spline\" or \"plummer\". To repeat or restart a run "
                "of v0.1.2, set it to \"plummer\" and gravity.tree_multipole to \"monopole\"");
        }
        if (gravity.theta < 0.0) {
            throw std::invalid_argument("gravity.theta must not be negative");
        }
        if (gravity.split_scale_cells <= 0.0) {
            throw std::invalid_argument("gravity.split_scale_cells must be positive");
        }
        if (gravity.cutoff_multiplier <= 0.0) {
            throw std::invalid_argument("gravity.cutoff_multiplier must be positive");
        }
    } else {
        throw std::invalid_argument(
            "gravity.solver must be one of: PM, TreePM");
    }
}

void SimulationParameters::validate_initial_conditions() const {
    if (ic.mode != "generate") return;
    // The power-spectrum table states its normalization as sigma8.
    if (!(cosmo.sigma8 >= 1e-9 && cosmo.sigma8 <= 1e9)) {
        throw std::invalid_argument(
            "Generated initial conditions require cosmology.sigma8 between 1e-9 and 1e9");
    }
    if (ic.max_mode_per_axis.has_value()
        && (*ic.max_mode_per_axis == 0
            || *ic.max_mode_per_axis > (box.N - 1) / 2)) {
        throw std::invalid_argument(
            "ic.max_mode_per_axis must be positive and satisfy 2*K < particles_per_dimension");
    }
    const std::uint64_t effective_max_mode =
        ic_effective_max_mode_per_axis();
    if (effective_max_mode == 0) {
        throw std::invalid_argument(
            "Generated IC particle lattice must admit at least one nonzero Fourier mode");
    }
    if (ic.lpt_order != 1 && ic.lpt_order != 2) {
        throw std::invalid_argument("ic.lpt_order must be 1 or 2");
    }
    // The growth table ends at a = 1.
    if (!(ic.power_spectrum_redshift >= 0.0 && ic.power_spectrum_redshift <= maximum_redshift)) {
        throw std::invalid_argument("ic.power_spectrum_redshift must lie between 0 and 1e9");
    }
    if (ic.power_spectrum_fidelity != "precision_boltzmann") {
        throw std::invalid_argument(
            "Generated cosmological ICs require ic.power_spectrum_fidelity="
            "precision_boltzmann and an externally produced linear spectrum");
    }
    if (derived_ic_mesh % box.N != 0) {
        throw std::invalid_argument(
            "Generated IC mesh must be an integer multiple of particles_per_dimension");
    }
    if (ic.lpt_order == 2
        && !hyowon::ic::projected_2lpt_source_mesh_is_alias_free(
            derived_ic_mesh, effective_max_mode)) {
        throw std::invalid_argument(
            "Generated projected 2LPT IC mesh must satisfy M > 3*K so quadratic alias images cannot contaminate the retained |m_i|<=K source band");
    }
    if (ic.amplitude_mode != "gaussian" && ic.amplitude_mode != "fixed") {
        throw std::invalid_argument("ic.amplitude_mode must be 'gaussian' or 'fixed'");
    }
    if (ic.phase_pairing != "independent"
        && ic.phase_pairing != "pair_a"
        && ic.phase_pairing != "pair_b") {
        throw std::invalid_argument(
            "ic.phase_pairing must be 'independent', 'pair_a', or 'pair_b'");
    }
}

void SimulationParameters::normalize_and_validate_output() {
    const core::Real a_start = 1.0 / (1.0 + time.z_start);
    const core::Real a_final = 1.0 / (1.0 + time.z_final);
    // Two distinct redshifts can round to one binary64 scale factor; a run
    // has to execute at least one step.
    if (!(a_start < a_final)) {
        throw std::invalid_argument(
            "start_redshift and final_redshift must give distinct increasing "
            "scale factors");
    }
    core::Real previous = a_start;
    for (const core::Real target : output.snapshot_scale_factors) {
        if (target <= a_start || target > a_final) {
            throw std::invalid_argument(
                "snapshot_scale_factors must lie strictly after a_start and at or before a_final");
        }
        if (!(target > previous)) {
            throw std::invalid_argument("snapshot_scale_factors must be strictly increasing");
        }
        previous = target;
    }
    output.format = lower_ascii(output.format);
    if (output.format != "hdf5") {
        throw std::invalid_argument("Only output format 'hdf5' is implemented");
    }
    if (output.root_directory.empty()) {
        throw std::invalid_argument("output.root_directory must not be empty");
    }
    if (output.snapshot_batch_particles == 0) {
        throw std::invalid_argument("output.snapshot_batch_particles must be >= 1");
    }
    if (validation.cadence_steps == 0) {
        throw std::invalid_argument("diagnostics.cadence_steps must be >= 1");
    }
}

void SimulationParameters::derive_physical_scales() {
    derived_d_mean = box.L / static_cast<core::Real>(box.N);
    derived_m_p = cosmology::units::particle_mass(cosmo.omega_m, box.L, box.N);

    if (derived_solver_kind == SolverKind::TreePM) {
        derived_r_s = gravity.split_scale_cells * (box.L / static_cast<core::Real>(box.N_mesh));
        if (!(derived_r_s >= 1e-9 * box.L)) {
            throw std::invalid_argument(
                "TreePM requires a split scale of at least 1e-9 of the box");
        }
        derived_r_cut = gravity.cutoff_multiplier * derived_r_s;
        if (const auto factor = gravity::softening_kernel_support_over_eps(softening_kernel());
            factor && !(*factor * static_cast<long double>(gravity.eps) < derived_r_cut)) {
            std::ostringstream message;
            message << "TreePM requires the entire softening support (" << *factor
                    << " times softening_comoving_Mpc_h) to fit inside r_cut";
            throw std::invalid_argument(message.str());
        }
        if (!(derived_r_cut < 0.5 * box.L)) {
            throw std::invalid_argument(
                "TreePM requires r_cut < L/2 so the minimum-image short-range neighborhood is unambiguous");
        }
    }

    derived_k_Nyq = std::numbers::pi * static_cast<core::Real>(box.N) / box.L;
}

void SimulationParameters::validate_and_derive() {
    validate_cosmology();
    resolve_and_validate_resolution();
    validate_time();
    validate_gravity();
    validate_initial_conditions();
    normalize_and_validate_output();
    derive_physical_scales();
}

} // namespace config
} // namespace hyowon
