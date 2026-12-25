#pragma once

#include "hyowon/analysis/analysis_request.hpp"
#include "hyowon/analysis/bispectrum.hpp"
#include "hyowon/analysis/halo_mass_function.hpp"
#include "hyowon/analysis/halo_shape.hpp"
#include "hyowon/analysis/matter_power_spectrum.hpp"
#include "hyowon/analysis/two_point_correlation.hpp"
#include "hyowon/halo/pair_links.hpp"
#include "hyowon/io/snapshot_descriptor.hpp"

#include <filesystem>
#include <iosfwd>
#include <string_view>
#include <vector>

namespace hyowon::app::nbody_analyze {

// Writes `# key=argument` on one line, unquoted (the snapshot arguments of the
// cross products); bytes below 0x20 are written as \u00XX.
void write_argument_csv_metadata(
    std::ostream& output,
    std::string_view key,
    std::string_view argument);

void write_particle_tracer_csv_metadata(std::ostream& output);

void write_single_snapshot_csv_metadata(
    std::ostream& output,
    const std::filesystem::path& source_snapshot,
    const io::SnapshotDescriptor& snapshot);

void write_particle_tracer_json_metadata(std::ostream& output);

analysis::HaloShapeOptions requested_shape_options(
    const analysis::AnalysisRequest& request);

// The lines on the tensor, its solver and its convergence test; every key
// starts with key_prefix.
void write_shape_tensor_csv_metadata(
    std::ostream& output,
    std::string_view key_prefix,
    const analysis::HaloShapeOptions& options);

void write_pk_csv(
    const std::filesystem::path& path,
    const std::vector<analysis::PowerSpectrumBin>& bins,
    const analysis::PowerSpectrumOptions& options,
    const analysis::AnalysisRequest& request,
    const io::SnapshotDescriptor& snapshot);

void write_hmf_csv(
    const std::filesystem::path& path,
    const analysis::HaloMassFunctionResult& hmf,
    const analysis::AnalysisRequest& request,
    const io::SnapshotDescriptor& snapshot);

void write_xi_csv(
    const std::filesystem::path& path,
    const analysis::TwoPointResult& xi,
    const analysis::AnalysisRequest& request,
    const io::SnapshotDescriptor& snapshot);

void write_bispectrum_csv(
    const std::filesystem::path& path,
    const std::vector<analysis::BispectrumBin>& bins,
    const analysis::BispectrumOptions& options,
    const analysis::AnalysisRequest& request,
    const io::SnapshotDescriptor& snapshot);

void write_pair_links_json(
    const std::filesystem::path& path,
    const halo::PairLinkSet& pair_links,
    const analysis::AnalysisRequest& request,
    const io::SnapshotDescriptor& earlier_snapshot,
    const io::SnapshotDescriptor& later_snapshot);

} // namespace hyowon::app::nbody_analyze
