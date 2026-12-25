#pragma once

#include "hyowon/analysis/analysis_request.hpp"

#include <filesystem>

namespace hyowon::app::nbody_analyze {

void run_pipeline(
    const analysis::AnalysisRequest& request,
    const std::filesystem::path& output_directory);

} // namespace hyowon::app::nbody_analyze