#pragma once

#include "hyowon/config/memory_policy.hpp"
#include "hyowon/core/types.hpp"
#include "hyowon/gravity/softening_kernel.hpp"
#include "hyowon/gravity/tree_multipole.hpp"

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace hyowon {
namespace config {

// Physical parameters default to invalid values, so that an omitted key cannot
// silently select a run.
struct CosmologyParams {
    core::Real h{std::numeric_limits<core::Real>::quiet_NaN()};
    core::Real omega_m{std::numeric_limits<core::Real>::quiet_NaN()};
    core::Real omega_lambda{std::numeric_limits<core::Real>::quiet_NaN()};
    core::Real omega_b{std::numeric_limits<core::Real>::quiet_NaN()};
    core::Real sigma8{std::numeric_limits<core::Real>::quiet_NaN()};
    core::Real n_s{std::numeric_limits<core::Real>::quiet_NaN()};
};

// Between these limits and those of core::require_admitted_particles, and with a
// softening length and a split scale of at least 1e-9 of the box, no mass, length,
// force or energy of a run can overflow, and one that underflows is as good as zero:
// no code behind them has to guard against either.
inline constexpr core::Real minimum_box_size = 1e-9; // Mpc/h
inline constexpr core::Real maximum_box_size = 1e9;
inline constexpr core::Real minimum_omega_m = 1e-9;
inline constexpr core::Real maximum_redshift = 1e9;

struct BoxParams {
    core::Real L{std::numeric_limits<core::Real>::quiet_NaN()};
    std::uint64_t N{0};
    std::uint64_t N_mesh{0};
};

enum class SolverKind { PM, TreePM };

struct GravityParams {
    // Invalid by default: no force method is chosen silently.
    std::string solver{""};
    core::Real eps{std::numeric_limits<core::Real>::quiet_NaN()};
    core::Real theta{std::numeric_limits<core::Real>::quiet_NaN()};
    core::Real split_scale_cells{std::numeric_limits<core::Real>::quiet_NaN()};
    core::Real cutoff_multiplier{std::numeric_limits<core::Real>::quiet_NaN()};
    bool deconvolve_cic{false};
    // Permits what require_permitted_lattice_start() refuses. It changes no
    // force, so no restart or physics identity holds it, and the run metadata
    // record it only when it is true.
    bool allow_amplified_lattice_images{false};
    // TreePM refuses an absent kernel. Validation sets Plummer for PM, which
    // has no softened force.
    std::optional<gravity::SofteningKernel> softening_kernel;
    gravity::TreeMultipole tree_multipole{gravity::TreeMultipole::SecondMoment};
};

struct TimeParams {
    core::Real z_start{std::numeric_limits<core::Real>::quiet_NaN()};
    core::Real z_final{std::numeric_limits<core::Real>::quiet_NaN()};
    core::Real delta_ln_a{std::numeric_limits<core::Real>::quiet_NaN()};
    // Only "global" is implemented.
    std::string step_policy{"global"};
};

struct ICParams {
    std::string mode{""};
    int lpt_order{0};

    // Zero in snapshot mode. Zero is also a valid seed, and a zero mesh selects
    // the automatic one.
    std::uint64_t seed{0};
    std::uint64_t mesh_per_dimension{0};
    // Largest generated mode number per axis, also of the 2LPT source. Empty: (N-1)/2.
    std::optional<std::uint64_t> max_mode_per_axis;

    std::string power_spectrum_file{""};
    core::Real power_spectrum_redshift{
        std::numeric_limits<core::Real>::quiet_NaN()};
    std::string power_spectrum_fidelity{""};
    std::string snapshot_file{""};
    // If not empty, the SHA-256 that snapshot_file must have.
    std::string expected_snapshot_sha256{""};
    std::string amplitude_mode{""};
    std::string phase_pairing{""};

    // The bytes of power_spectrum_file and their SHA-256; not configuration keys.
    std::shared_ptr<const std::string> power_spectrum_table;
    std::string power_spectrum_sha256;
};

struct OutputParams {
    std::vector<core::Real> snapshot_scale_factors;
    // Only "hdf5" is implemented.
    std::string format{"hdf5"};
    std::uint64_t restart_cadence_steps{0};
    std::string root_directory{"runs"};
    std::string run_label{""};
    bool timestamped_run_directory{true};
    // I/O batching only; does not alter numerical state.
    std::uint64_t snapshot_batch_particles{1ULL << 16};
};

struct ValidationParams {
    bool write_diagnostics{false};
    // Energies and force balance are measured at the start, at every step whose
    // index in the run is a multiple of this, and at the last step. They only
    // read the particles, so a restart may change it.
    std::uint64_t cadence_steps{1};
};

struct RuntimeParams {
    // Zero selects the number of threads automatically.
    std::uint64_t num_threads{0};
    bool mpi_enabled{false};
};

class SimulationParameters {
public:
    // Relies on the checks of ConfigLoader, its one caller in the programs: the
    // keys that each solver and IC mode requires are set, and those it does not
    // take are left at their defaults. The softening kernel of TreePM is required
    // here, so that the refusal can recommend one.
    SimulationParameters(CosmologyParams c,
                         BoxParams b,
                         GravityParams g,
                         TimeParams t,
                         ICParams i,
                         OutputParams o,
                         RuntimeParams r,
                         ValidationParams v,
                         MemoryPolicyParams m);

    const CosmologyParams& get_cosmology() const noexcept { return cosmo; }
    const BoxParams& get_box() const noexcept { return box; }
    const GravityParams& get_gravity() const noexcept { return gravity; }
    const TimeParams& get_time() const noexcept { return time; }
    const ICParams& get_ic() const noexcept { return ic; }
    const OutputParams& get_output() const noexcept { return output; }
    const ValidationParams& get_validation() const noexcept { return validation; }
    const RuntimeParams& get_runtime() const noexcept { return runtime; }
    const MemoryPolicyParams& get_memory_policy() const noexcept {
        return memory_policy;
    }

    const std::string& config_file_sha256() const noexcept { return config_file_sha256_; }
    const std::string& effective_config_sha256() const noexcept { return effective_config_sha256_; }

    SolverKind solver_kind() const noexcept { return derived_solver_kind; }
    core::Real d_mean() const noexcept { return derived_d_mean; }
    core::Real particle_mass() const noexcept { return derived_m_p; }
    core::Real r_s() const noexcept { return derived_r_s; }
    core::Real r_cut() const noexcept { return derived_r_cut; }
    core::Real k_Nyq() const noexcept { return derived_k_Nyq; }
    core::Real eps() const noexcept { return gravity.eps; }
    gravity::SofteningKernel softening_kernel() const noexcept { return *gravity.softening_kernel; }
    // Monopole for pure PM, which has no tree.
    gravity::TreeMultipole tree_multipole() const noexcept { return gravity.tree_multipole; }
    // Whether a start with the particles still next to their lattice needs the
    // permission: CIC compensation can amplify the images of that lattice on a
    // finer force mesh.
    bool lattice_start_needs_permission() const {
        return solver_kind() == SolverKind::PM && gravity.deconvolve_cic && box.N_mesh > box.N;
    }
    void require_permitted_lattice_start() const {
        if (lattice_start_needs_permission() && !gravity.allow_amplified_lattice_images) {
            throw std::invalid_argument(
                "gravity.deconvolve_cic = true can cause large force errors for particles that "
                "start next to their lattice when box.pm_mesh_per_dimension exceeds "
                "box.particles_per_dimension, because CIC compensation amplifies the images of "
                "the lattice. Use false for routine starts. To study this error or to repeat an "
                "earlier run, set gravity.allow_amplified_lattice_images = true. See \"Force "
                "accuracy on a lattice start\" in the user guide");
        }
    }

    std::uint64_t ic_mesh_per_dimension() const noexcept { return derived_ic_mesh; }
    // Of generated initial conditions.
    std::uint64_t ic_effective_max_mode_per_axis() const {
        return ic.max_mode_per_axis.value_or((box.N - 1) / 2);
    }
    std::uint64_t num_particles() const noexcept { return derived_num_particles; }

    // Set only when a snapshot IC has been read.
    const std::string& verified_snapshot_ic_sha256() const noexcept {
        return runtime_provenance->verified_snapshot_ic_sha256;
    }

    // The RunMetadataJson of that snapshot, as read with its digest.
    const std::string& verified_snapshot_ic_run_metadata_json() const noexcept {
        return runtime_provenance->verified_snapshot_ic_run_metadata_json;
    }

    // Snapshot admission calls this once, with the digest of the opened file,
    // which it has checked against ic.expected_snapshot_sha256.
    void set_verified_snapshot_ic_provenance(
        std::string sha256,
        std::string run_metadata_json) const {
        runtime_provenance->verified_snapshot_ic_sha256 = std::move(sha256);
        runtime_provenance->verified_snapshot_ic_run_metadata_json =
            std::move(run_metadata_json);
    }

private:
    friend class ConfigLoader;
    std::string config_file_sha256_;
    std::string effective_config_sha256_;

    struct RuntimeProvenanceState {
        std::string verified_snapshot_ic_sha256;
        std::string verified_snapshot_ic_run_metadata_json;
    };

    CosmologyParams cosmo;
    BoxParams box;
    GravityParams gravity;
    TimeParams time;
    ICParams ic;
    OutputParams output;
    ValidationParams validation;
    RuntimeParams runtime;
    MemoryPolicyParams memory_policy;

    SolverKind derived_solver_kind{SolverKind::PM};
    core::Real derived_d_mean{0.0};
    core::Real derived_m_p{0.0};
    core::Real derived_r_s{0.0};
    core::Real derived_r_cut{0.0};
    core::Real derived_k_Nyq{0.0};
    std::uint64_t derived_ic_mesh{0};
    std::uint64_t derived_num_particles{0};
    std::shared_ptr<RuntimeProvenanceState> runtime_provenance{
        std::make_shared<RuntimeProvenanceState>()};

    void validate_cosmology();
    void resolve_and_validate_resolution();
    void validate_time() const;
    void validate_gravity();
    void validate_initial_conditions() const;
    void normalize_and_validate_output();
    void derive_physical_scales();
    void validate_and_derive();
};

} // namespace config
} // namespace hyowon
