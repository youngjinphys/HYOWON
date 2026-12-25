// Initial conditions, generated (1LPT/2LPT on the particle lattice) or read
// from a native snapshot. The caller gets particles only after all checks
// have passed.
#pragma once

#include "hyowon/core/particle_store.hpp"
#include "hyowon/config/simulation_parameters.hpp"
#include "hyowon/cosmology/cosmology_model.hpp"
#include "hyowon/io/snapshot_descriptor.hpp"
#include "hyowon/io/verified_snapshot_source.hpp"

#include <string>

namespace hyowon {
namespace ic {

class InitialConditions {
public:
    // Snapshot admission, shared by serial and distributed ingestion and by
    // restart: the configured file, opened and hashed, with a descriptor that
    // matches the configuration.
    struct AdmittedSnapshot {
        io::VerifiedSnapshotSource source;
        io::SnapshotDescriptor descriptor;
    };
    static AdmittedSnapshot open_snapshot(
        const config::SimulationParameters& config);

    // Records the digest and RunMetadataJson that rank 0 passes in the
    // configuration of every rank; the peers pass empty strings. Collective
    // for size > 1.
    static void publish_snapshot_provenance(
        const config::SimulationParameters& config,
        const std::string& sha256,
        const std::string& run_metadata_json,
        int size);

    // Reads the configured snapshot into `particles` in one process.
    static void load_snapshot(
        const config::SimulationParameters& config,
        core::ParticleStore& particles);

    // For a restart: reads the digest and RunMetadataJson of the configured
    // source snapshot again, without its particles, after checking it against
    // the configuration. Rank 0 alone opens it. Collective for size > 1.
    static void admit_snapshot_provenance(
        const config::SimulationParameters& config,
        int rank,
        int size);

    // Fills `particles` and returns the text of initial_conditions.json. Only the
    // IC mesh is planned, not the evolution PM mesh.
    static std::string generate(
        const config::SimulationParameters& config,
        const cosmology::CosmologyModel& cosmo,
        core::ParticleStore& particles);
};

} // namespace ic
} // namespace hyowon
