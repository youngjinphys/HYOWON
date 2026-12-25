#pragma once

#include "hyowon/validation/force_energy_work.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>

namespace hyowon::validation {

struct LayzerIrvineSampleRecord {
    std::uint64_t step{0};
    double scale_factor_start{0.0};
    double scale_factor_end{0.0};
    double delta_ln_a{0.0};
    double kinetic_energy{0.0};
    double potential_energy_raw{0.0};
    double cic_self_energy{0.0};
    double potential_energy_pair{0.0};
    double initial_energy{0.0};
    double source_start{0.0};
    double source{0.0};
    double integrated_source{0.0};
    double residual{0.0};
    double ratio{0.0};
    std::optional<ForceEnergyWorkIntervalRecord> force_energy_work;
};

void write_layzer_irvine_timeline_atomic(
    std::span<const LayzerIrvineSampleRecord> samples,
    std::uint64_t sample_cadence_steps,
    const std::filesystem::path& path);

} // namespace hyowon::validation
