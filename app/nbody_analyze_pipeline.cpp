#include "nbody_analyze_pipeline.hpp"

#include "nbody_analyze_field_stage.hpp"
#include "nbody_analyze_halo_stage.hpp"
#include "nbody_analyze_pair_link_stage.hpp"

#include "hyowon/analysis/two_point_correlation.hpp"
#include "hyowon/core/particle_store.hpp"
#include "hyowon/io/analysis_snapshot_reader.hpp"
#include "hyowon/io/metadata.hpp"
#include "hyowon/io/snapshot_descriptor.hpp"

#include <cstddef>
#include <iostream>
#include <optional>
#include <stdexcept>

namespace hyowon::app::nbody_analyze {

void run_pipeline(
    const analysis::AnalysisRequest& request,
    const std::filesystem::path& output_directory) {
    const io::AnalysisSnapshot input(request.snapshot_path);
    const io::SnapshotDescriptor& snapshot = input.descriptor;
    const std::size_t memory_budget = request.resource_policy.memory_budget_bytes();

    // Check every other input before the first particle is read.
    std::optional<io::AnalysisSnapshot> cross;
    if (!request.cross_snapshot.empty()) {
        cross.emplace(request.cross_snapshot);
        io::require_field_comparison_match(cross->descriptor, snapshot);
        if (request.write_cross_phase_space_summary) {
            if (cross->descriptor.scale_factor != snapshot.scale_factor) {
                throw std::invalid_argument(
                    "phase-space cross summary requires reference and candidate at the exact same epoch");
            }
            if (cross->descriptor.particles_per_dimension
                != snapshot.particles_per_dimension) {
                throw std::invalid_argument(
                    "phase-space cross summary requires the same particles-per-dimension coordinate");
            }
        }
    }
    std::optional<io::AnalysisSnapshot> progenitor;
    if (!request.progenitor_snapshot.empty()) {
        progenitor.emplace(request.progenitor_snapshot);
        io::require_pair_link_match(progenitor->descriptor, snapshot);
    }

    // The 2PCF estimator uses the volume of full spherical shells, which is exact
    // only while the shell lies inside the minimum-image cube: r <= L/2.
    if (request.xi_max_radius.has_value()) {
        analysis::require_two_point_radius_support(
            snapshot.box_size_Mpc_h, *request.xi_max_radius);
    }

    auto particles = input.read_particles(memory_budget);

    run_field_statistics_stage(
        request,
        snapshot,
        cross ? &*cross : nullptr,
        particles,
        output_directory);

    if (!request.skip_halos) {
        const auto metadata = io::RunMetadata::from_snapshot_analysis(
            snapshot,
            request.snapshot_path,
            request.resource_policy);
        const auto pair_link_candidates = run_halo_stage(
            request,
            snapshot,
            metadata,
            particles,
            output_directory);
        if (progenitor) {
            particles = core::ParticleStore{};
            run_pair_link_stage(
                request,
                *progenitor,
                snapshot,
                pair_link_candidates,
                output_directory);
        }
    }

    std::cout << "Analyzed snapshot '" << request.snapshot_path
              << "' at a=" << snapshot.scale_factor
              << "; field_mesh=" << request.field_mesh << '\n';
}

} // namespace hyowon::app::nbody_analyze
