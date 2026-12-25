#pragma once

#include "hyowon/runtime/runtime_context.hpp"

#include <filesystem>

namespace hyowon::io {

// Writes execution_provenance.json: the start-up observations of `context`.
void write_execution_provenance(
    const std::filesystem::path& diagnostics_directory,
    const runtime::RuntimeContext& context);

} // namespace hyowon::io
