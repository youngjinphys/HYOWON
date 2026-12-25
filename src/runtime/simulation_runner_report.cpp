#include "hyowon/runtime/simulation_runner.hpp"

#include "hyowon/io/durable_publication.hpp"
#include "hyowon/io/metadata.hpp"
#include "hyowon/runtime/mpi_collective_stage.hpp"
#include "hyowon/validation/diagnostics.hpp"

#include <algorithm>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <string>

namespace hyowon::runtime {

void SimulationRunner::write_initial_condition_evidence() const {
    run_mpi_stage(
        runtime_context_.size(),
        "Generated initial-condition diagnostic publication", [&] {
        if (runtime_context_.rank() != 0
            || !initial_condition_evidence_.has_value()) {
            return;
        }
        const auto output_path =
            artifact_layout_.diagnostics_directory()
            / "initial_conditions.json";
        io::publish_text(
            output_path,
            *initial_condition_evidence_ + "\n",
            "initial-condition diagnostics");
        std::cout
            << "Wrote " << output_path.string()
            << " before evolution.\n";
    });
}

void SimulationRunner::write_validation_report(
    std::span<const core::Real> force_balance,
    std::optional<core::Real> layzer_irvine_max_ratio) const {
    if (runtime_context_.rank() != 0) return;

    validation::DiagnosticReport report(io::RunMetadata::from_config(config_, true, restart_parent_));

    report.add_check({
        "layzer_irvine_max_ratio",
        layzer_irvine_max_ratio.value_or(std::numeric_limits<core::Real>::quiet_NaN()),
        "dimensionless",
        restart_parent_.has_value()
            ? "Maximum global |residual|/max(|K|, |W|) over the sampled steps since restart with the CIC self-energy subtracted from W; the samples before the restart are not known here. See layzer_irvine_timeline.json"
            : "Single-run maximum global |residual|/max(|K|, |W|) over the sampled steps with the CIC self-energy subtracted from W. See layzer_irvine_timeline.json"
    });
    // The first force refresh is always measured.
    report.add_check({
        "force_balance_final_relative_residual",
        force_balance.back(),
        "dimensionless",
        "Instantaneous ||sum_i m_i a_i||/sum_i m_i||a_i|| at the final sampled force solve"
    });
    report.add_check({
        "force_balance_max_relative_residual",
        *std::max_element(force_balance.begin(), force_balance.end()),
        "dimensionless",
        "Maximum instantaneous internal-force residual over the sampled force solves of the current execution segment"
    });
    if (peak_drift_) {
        report.add_check({
            "max_kdk_drift_displacement",
            peak_drift_->value,
            "Mpc/h",
            "Peak norm of the computed pre-wrap KDK drift vector over completed steps of this execution segment; first attained at step "
                + std::to_string(peak_drift_->step)
        });
        report.add_check({
            "max_kdk_drift_scale_factor",
            peak_drift_->scale_factor,
            "scale_factor",
            "End scale factor of the first completed step attaining the pre-wrap drift peak"
        });
        report.add_check({
            "max_kdk_drift_over_mean_spacing",
            peak_drift_->value / config_.d_mean(),
            "dimensionless",
            "Peak pre-wrap KDK drift norm divided by the configured mean interparticle spacing"
        });
        report.add_check({
            "max_kdk_drift_over_pm_cell",
            peak_drift_->value
                / (config_.get_box().L / config_.get_box().N_mesh),
            "dimensionless",
            "Peak pre-wrap KDK drift norm divided by the PM cell size"
        });
        if (config_.solver_kind() == config::SolverKind::TreePM) {
            report.add_check({
                "max_kdk_drift_over_softening",
                peak_drift_->value / config_.eps(),
                "dimensionless",
                "Peak pre-wrap KDK drift norm divided by the TreePM Plummer-equivalent softening length"
            });
        }
    }

    io::publish_text(
        artifact_layout_.validation_report_path(),
        report.to_json() + "\n",
        "validation report");
}

} // namespace hyowon::runtime
