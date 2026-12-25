#pragma once

#include "hyowon/core/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace hyowon::analysis {

// Execution settings of the analyzer. The thread count can change the last digits
// of an FFT estimator through the summation order and the FFT plan.
struct AnalysisResourcePolicy {
    // See runtime::configure_host_threads.
    std::size_t requested_threads{0};
    // Limit for the particle arrays and for the workspaces that check it, not for
    // the memory of the process. Zero means no limit.
    core::Real memory_budget_gib{0.0};
    // Rounded up, so that zero keeps its meaning; the bound only keeps the
    // conversion defined.
    std::size_t memory_budget_bytes() const noexcept {
        return static_cast<std::size_t>(
            std::ceil(std::min(memory_budget_gib * 0x1p30, 0x1p62)));
    }
};

} // namespace hyowon::analysis
