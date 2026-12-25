#pragma once

#include "hyowon/core/types.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace hyowon::config {
class SimulationParameters;
}

namespace hyowon::io {

class VerifiedSnapshotSource;

// The generator parameters recorded in a snapshot. `available` is false if the
// snapshot was made from a source whose generator parameters were not verified.
struct SnapshotGenerationProvenance {
    bool available{false};
    std::uint64_t seed{0};
    std::uint64_t ic_mesh_per_dimension{0};
    // Both empty if not available; the requested K is also empty for the default
    // particle window.
    std::optional<std::uint64_t> ic_max_mode_per_axis;
    std::optional<std::uint64_t> ic_effective_max_mode_per_axis;
    int lpt_order{0};
    std::string power_spectrum_sha256;
    core::Real power_spectrum_redshift{0.0};
    std::string power_spectrum_fidelity;
    std::string ic_amplitude_mode;
    std::string ic_phase_pairing;
    std::string ic_lattice_convention;
};

// The physics metadata of a native snapshot, read before its particles.
struct SnapshotDescriptor {
    core::Real scale_factor{0.0};
    core::Real box_size_Mpc_h{0.0};
    core::Real omega_m{0.0};
    core::Real omega_lambda{0.0};
    core::Real omega_b{0.0};
    core::Real hubble_param{0.0};

    std::uint64_t particle_count{0};
    // Zero if the file holds a mass for each particle.
    core::Real uniform_particle_mass{0.0};
    bool uniform_mass() const noexcept { return uniform_particle_mass > 0.0; }

    std::uint64_t particles_per_dimension{0};
    std::uint64_t pm_mesh_per_dimension{0};
    core::Real softening_comoving_Mpc_h{0.0};
    core::Real sigma8{0.0};
    core::Real spectral_index_ns{0.0};
    SnapshotGenerationProvenance generation_provenance;
    // Metadata declares generated particles at the configuration start epoch
    // within the epoch comparison tolerance, not measured lattice proximity.
    bool unevolved_ic{false};

    std::string physics_fingerprint;
    std::string run_metadata_json;

    // SHA-256 of this file, not of the IC file that it came from.
    std::string native_snapshot_object_sha256;
};

// The caller calls source.verify_unchanged() after its last read from it.
SnapshotDescriptor read_snapshot_descriptor(
    const VerifiedSnapshotSource& source);

// Refuses particles whose total mass does not fit Omega_m and the box. A run that
// starts from a snapshot passes its own values, because its snapshots record them
// with the same masses; hyowon_analyze passes the recorded ones. A uniform mass has
// to fit both: see read_snapshot_descriptor and
// require_snapshot_initial_condition_match. The readers of per-particle masses pass
// their exactly rounded sum.
void require_total_mass(
    core::Real total_mass, core::Real omega_m, core::Real box_size_Mpc_h,
    std::uint64_t particles_per_dimension);

// The generator parameters in a RunMetadataJson.
SnapshotGenerationProvenance read_snapshot_generation_provenance(
    std::string_view run_metadata_json);

// Refuses a snapshot IC that does not fit the configuration.
void require_snapshot_initial_condition_match(
    const config::SimulationParameters& config,
    const SnapshotDescriptor& descriptor);

// A field comparison needs two snapshots of the same box; physics and
// resolution may differ.
void require_field_comparison_match(
    const SnapshotDescriptor& reference,
    const SnapshotDescriptor& candidate);

// Pair links require compatible declared descriptors in increasing epoch order.
// Consistent particle identities across snapshots are a caller premise.
void require_pair_link_match(
    const SnapshotDescriptor& earlier,
    const SnapshotDescriptor& later);

} // namespace hyowon::io
