#include "hyowon/io/run_artifact_layout.hpp"
#include "hyowon/io/durable_publication.hpp"

#include <string>

namespace hyowon::io {

// Traversal components stay until the filesystem resolves them: link/.. refers to
// the target's parent, which need not be the link's parent.
RunArtifactLayout::RunArtifactLayout(const std::filesystem::path& run_directory)
    : run_directory_(std::filesystem::absolute(run_directory)) {}

std::filesystem::path RunArtifactLayout::snapshots_directory() const {
    return run_directory_ / "snapshots";
}

std::filesystem::path RunArtifactLayout::checkpoints_directory() const {
    return run_directory_ / "checkpoints";
}

std::filesystem::path RunArtifactLayout::diagnostics_directory() const {
    return run_directory_ / "diagnostics";
}

std::filesystem::path RunArtifactLayout::snapshot_path(
    int snapshot_index) const {
    return snapshots_directory()
        / ("snapshot_" + std::to_string(snapshot_index) + ".hdf5");
}

std::filesystem::path RunArtifactLayout::restart_base_path() const {
    return checkpoints_directory() / "restart";
}

std::filesystem::path RunArtifactLayout::layzer_irvine_timeline_path() const {
    return diagnostics_directory() / "layzer_irvine_timeline.json";
}

std::filesystem::path RunArtifactLayout::validation_report_path() const {
    return diagnostics_directory() / "runtime_diagnostics.json";
}

void RunArtifactLayout::prepare_directories_exclusive() const {
    create_directory_exclusive(snapshots_directory(), "Snapshot artifact directory");
    create_directory_exclusive(checkpoints_directory(), "Checkpoint artifact directory");
    create_directory_exclusive(diagnostics_directory(), "Diagnostic artifact directory");
}

} // namespace hyowon::io
