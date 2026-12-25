#include "mpi_session.hpp"
#include "hyowon/build_info.hpp"
#include "hyowon/config/config_loader.hpp"
#include "hyowon/config/simulation_parameters.hpp"
#include "hyowon/io/durable_publication.hpp"
#include "hyowon/io/hdf5_handle.hpp"
#include "hyowon/io/metadata.hpp"
#include "hyowon/io/run_artifact_layout.hpp"
#include "hyowon/io/runtime_provenance.hpp"
#include "hyowon/runtime/mpi_string_broadcast.hpp"
#include "hyowon/runtime/mpi_collective_stage.hpp"
#include "hyowon/runtime/runtime_context.hpp"
#include "hyowon/runtime/simulation_runner.hpp"
#include "hyowon/time/time_stepper.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace hyowon;

namespace {

// Everything the command line selects. Every rank reads it for itself.
struct LaunchRequest {
    config::SimulationParameters config;
    std::optional<std::filesystem::path> restart;
    // Text that must be the same on every rank.
    std::string identity;
};

LaunchRequest read_launch_request(int argc, char** argv) {
    std::vector<std::string> overrides;
    std::optional<std::filesystem::path> restart;
    for (int index = 2; index < argc; ++index) {
        const std::string_view option(argv[index]);
        const bool has_value = index + 1 < argc;
        if (option == "--restart") {
            if (!has_value || argv[index + 1][0] == '\0') {
                throw std::invalid_argument(
                    "--restart requires a non-empty checkpoint directory path");
            }
            if (restart.has_value()) {
                throw std::invalid_argument("--restart may be specified only once");
            }
            restart = std::filesystem::absolute(argv[++index]);
        } else if (option == "--set") {
            if (!has_value) {
                throw std::invalid_argument("--set requires section.key=value");
            }
            overrides.emplace_back(argv[++index]);
        } else {
            throw std::invalid_argument(
                "Unknown HYOWON option: " + std::string(option));
        }
    }
    auto config = config::ConfigLoader::load_with_identity(argv[1], overrides);
    std::string identity = std::string(build_info::VERSION)
        + "\nsource_digest=" + std::string(build_info::SOURCE_DIGEST)
        + '\n' + config.effective_config_sha256();
    // Builds that differ in these options make different collective calls. The
    // restart path comes last, since it may contain any byte.
#ifdef HYOWON_HAS_FFTW_MPI
    identity += "\nfftw_mpi=1";
#else
    identity += "\nfftw_mpi=0";
#endif
#ifdef HYOWON_HAS_FFTW_THREADS
    identity += "\nfftw_threads=1";
#else
    identity += "\nfftw_threads=0";
#endif
    identity += '\n' + (restart.has_value() ? restart->string() : std::string{});
    return {std::move(config), std::move(restart), std::move(identity)};
}

std::string utc_timestamp() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t value = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
    gmtime_r(&value, &tm);
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << std::put_time(&tm, "%Y%m%d_%H%M%S");
    return out.str();
}

// Flush a run directory this process has just created, and its entry in the
// output root. If that fails, the still empty directory is removed again, so
// that it does not block a retry under the same run label.
void sync_new_run_directory(const std::filesystem::path& created) {
    try {
        io::sync_new_directory(created);
    } catch (...) {
        std::error_code cleanup_error;
        std::filesystem::remove(created, cleanup_error);
        throw;
    }
}

// Creates root/base. If that name is taken, add_suffix tries root/base_001,
// root/base_002 and so on instead of refusing.
std::filesystem::path create_new_directory(
    const std::filesystem::path& root,
    const std::string& base,
    bool add_suffix) {
    io::create_directories_durable(root);
    for (std::uint64_t suffix = 0;; ++suffix) {
        std::string name = base;
        if (suffix != 0) {
            name += (suffix < 10 ? "_00" : suffix < 100 ? "_0" : "_") + std::to_string(suffix);
        }
        const std::filesystem::path candidate = root / name;
        std::error_code error;
        if (std::filesystem::create_directory(candidate, error)) {
            sync_new_run_directory(candidate);
            return candidate;
        }
        if (error) {
            throw std::runtime_error(
                "Failed to create run directory '" + candidate.string() + "': "
                + error.message());
        }
        if (!add_suffix) {
            throw std::runtime_error(
                "Exact run directory already exists; refusing an automatic suffix: "
                + candidate.string());
        }
    }
}

// The configured label names the run directory verbatim. It must be one
// plain path component: control characters would reach the console line that
// reports the run directory, and path syntax would leave the output root.
std::string default_run_label(const config::SimulationParameters& config) {
    const std::string& configured_label = config.get_output().run_label;
    if (!configured_label.empty()) {
        const std::filesystem::path label_path(configured_label);
        const bool has_control_character = std::any_of(
            configured_label.begin(), configured_label.end(),
            [](char c) {
                const unsigned char u = static_cast<unsigned char>(c);
                return u < 0x20U || u == 0x7fU;
            });
        if (has_control_character
            || label_path.has_root_path()
            || label_path.filename() != label_path
            || label_path == "." || label_path == "..") {
            throw std::invalid_argument(
                "output.run_label must be a single directory name, without "
                "control characters, path separators, or '.'/'..' components");
        }
        return configured_label;
    }
    std::ostringstream automatic;
    automatic.imbue(std::locale::classic());
    automatic.exceptions(std::ios::badbit | std::ios::failbit);
    automatic << config.get_gravity().solver
              << "_L" << std::fixed << std::setprecision(0)
              << std::round(config.get_box().L)
              << "_N" << config.get_box().N
              << "_M" << config.get_box().N_mesh;
    // A snapshot run draws no realisation, so it has no seed to name.
    if (config.get_ic().mode == "generate") {
        automatic << "_seed" << config.get_ic().seed;
    } else {
        automatic << "_snapshot";
    }
    return automatic.str();
}

// Rank 0 creates the run directory; every rank learns its name.
std::filesystem::path create_run_directory(
    const config::SimulationParameters& config, int rank, int size) {
    std::string selected;
    runtime::run_mpi_stage(size, "Creation of the run directory", [&] {
        if (rank != 0) return;
        const auto root = std::filesystem::absolute(config.get_output().root_directory);
        const bool timestamped = config.get_output().timestamped_run_directory;
        const std::string label = default_run_label(config);
        selected = create_new_directory(
            root, timestamped ? utc_timestamp() + "_" + label : label, timestamped).string();
    });
    return runtime::broadcast_string_collective(selected, size, "Run directory path");
}

// Removes the directory of a run that stopped before it wrote anything, so that
// the same output.run_label can be used again. Nothing is removed unless the
// directory holds only empty subdirectories of its layout. Best effort.
void remove_unused_run_directory(
    const std::filesystem::path& run_directory) noexcept {
    try {
        const io::RunArtifactLayout layout(run_directory);
        const std::array<std::filesystem::path, 3> skeleton{
            layout.snapshots_directory(),
            layout.checkpoints_directory(),
            layout.diagnostics_directory()};
        const auto is_empty_directory = [](const std::filesystem::path& path) {
            std::error_code error;
            const auto status = std::filesystem::symlink_status(path, error);
            return !error && std::filesystem::is_directory(status)
                && std::filesystem::is_empty(path, error) && !error;
        };
        std::error_code error;
        for (std::filesystem::directory_iterator entry(
                 layout.run_directory(), error), end;
             !error && entry != end; entry.increment(error)) {
            const bool in_skeleton = std::find(
                skeleton.begin(), skeleton.end(), entry->path())
                != skeleton.end();
            if (!in_skeleton || !is_empty_directory(entry->path())) return;
        }
        if (error) return;
        for (const auto& path : skeleton) std::filesystem::remove(path, error);
        std::filesystem::remove(layout.run_directory(), error);
    } catch (...) {
    }
}

void write_build_provenance(const std::filesystem::path& run_directory) {
    io::publish_text(
        run_directory / "build_provenance.json",
        build_info::provenance_json("build_provenance"),
        "build provenance");
}

void write_run_metadata(
    const std::filesystem::path& run_directory,
    const config::SimulationParameters& config,
    bool run_completed,
    const std::optional<std::string>& restart_parent) {
    io::publish_text(
        run_directory / "run_metadata.json",
        io::RunMetadata::from_config(config, run_completed, restart_parent).to_json(), "run metadata",
        run_completed ? io::ExistingOutput::Replace : io::ExistingOutput::Refuse);
}

void run_simulation(
    const LaunchRequest& request,
    const time::TimeStepper& schedule,
    const std::filesystem::path& run_directory,
    const runtime::RuntimeContext& process_context) {
    const config::SimulationParameters& config = request.config;
    const int rank = process_context.rank();
    const int size = process_context.size();

    std::unique_ptr<runtime::SimulationRunner> runner;
    const io::RunArtifactLayout artifact_layout(run_directory);
    runtime::run_mpi_stage(size, "Preparation of the run directory", [&] {
        if (rank == 0) artifact_layout.prepare_directories_exclusive();
    });
    runtime::run_mpi_stage(size, "Runner construction", [&] {
        runner = std::make_unique<runtime::SimulationRunner>(
            config, schedule, artifact_layout, process_context);
    });

    if (rank == 0) {
        std::cout << "========================================\n"
                  << " HYOWON v" << build_info::VERSION << ' '
                  << build_info::RELEASE_STAGE << ": PM/TreePM Runtime\n"
                  << " run_dir=" << run_directory.string() << "\n"
                  << "========================================\n";
    }

    runtime::run_mpi_stage(size, "Runner initialization", [&] {
        if (request.restart.has_value()) {
            runner->initialize_from_restart(request.restart->string());
        } else {
            runner->initialize();
        }
    });
    runtime::run_mpi_stage(size, "Writing of the run metadata", [&] {
        if (rank != 0) return;
        write_run_metadata(run_directory, config, false, runner->restart_parent());
        write_build_provenance(run_directory);
    });
    runtime::run_mpi_stage(size, "Dynamics", [&] { runner->run(); });
    runtime::run_mpi_stage(size, "Writing of the final run metadata", [&] {
        if (rank == 0) {
            write_run_metadata(run_directory, config, true, runner->restart_parent());
        }
    });

    // The run is complete. A record of the execution that cannot be written is
    // reported and does not fail it.
    if (rank != 0) return;
    try {
        io::write_execution_provenance(
            artifact_layout.diagnostics_directory(), process_context);
    } catch (const std::exception& exception) {
        std::cerr << (std::string("HYOWON warning: could not record the execution: ")
                      + exception.what() + '\n');
    }
}

void launch(int argc, char** argv, int rank, int size) {
    std::optional<LaunchRequest> request;
    runtime::run_mpi_stage(size, "Reading of the configuration", [&] {
        request.emplace(read_launch_request(argc, argv));
    });
    runtime::require_same_text_on_all_ranks(
        request->identity, size,
        "MPI ranks require the same HYOWON version and program sources (compare "
        "hyowon --version on each node), FFTW build options, configuration, "
        "overrides and restart path");
    const config::SimulationParameters& config = request->config;
    if (size > 1 && !config.get_runtime().mpi_enabled) {
        throw std::runtime_error(
            "A multi-rank launch requires runtime.mpi_enabled=true");
    }

    const runtime::RuntimeContext process_context(config.get_runtime());
    // Refuse a configuration that cannot run before anything is created on
    // disk. A restart keeps the epoch its checkpoint records.
    std::optional<time::TimeStepper> schedule;
    runtime::run_mpi_stage(size, "Time-step schedule", [&] {
        if (!request->restart.has_value() && config.get_ic().mode == "generate") {
            config.require_permitted_lattice_start();
        }
        const auto& interval = config.get_time();
        schedule.emplace(
            1.0 / (1.0 + interval.z_start), 1.0 / (1.0 + interval.z_final),
            interval.delta_ln_a, config.get_output().snapshot_scale_factors);
    });
    // Each rank builds the table with its own math library, whose log and exp
    // may round differently on another node. Ranks that disagreed would
    // advance their particles over different intervals without any error.
    const auto& boundaries = schedule->boundaries();
    runtime::require_same_text_on_all_ranks(
        {reinterpret_cast<const char*>(boundaries.data()),
         boundaries.size() * sizeof(core::Real)},
        size,
        "MPI ranks require identical realized KDK boundary tables");

    const auto run_directory = create_run_directory(config, rank, size);
    std::exception_ptr failure;
    try {
        run_simulation(*request, *schedule, run_directory, process_context);
    } catch (...) {
        failure = std::current_exception();
        // Before the agreement below, after which any rank may end the job.
        if (rank == 0) remove_unused_run_directory(run_directory);
    }
    runtime::synchronize_mpi_exception(failure, size, "Simulation");
}

} // namespace

int main(int argc, char** argv) {
    // Enough digits to read a number back exactly.
    std::cout.precision(std::numeric_limits<double>::max_digits10);
    if (build_info::write_version_if_requested(argc, argv, std::cout)) {
        return std::cout ? 0 : 1;
    }
    const bool help = argc == 2 && (std::string_view(argv[1]) == "--help"
                                    || std::string_view(argv[1]) == "-h");
    if (argc < 2 || help) {
        std::ostream& out = help ? std::cout : std::cerr;
        out << "Usage:\n  " << (argc > 0 ? argv[0] : "hyowon")
            << " <config.toml> [--restart <checkpoint-directory>] "
               "[--set section.key=value ...]\n";
        if (help) {
            out << "  --version  Print build-time source identity without starting a run.\n";
        }
        return help ? 0 : 1;
    }

    const app::MpiSession mpi;
    try {
        // The first HDF5 call of the process; it follows MPI start-up (see
        // io::prepare_hdf5_library).
        io::prepare_hdf5_library();
        launch(argc, argv, mpi.rank(), mpi.size());
        return 0;
    } catch (const std::exception& error) {
        // Every rank may report the agreed failure. One insertion per line
        // keeps the unbuffered lines of different ranks from interleaving.
        std::cerr << (std::string("HYOWON fatal: ") + error.what() + '\n');
    }
    if (mpi.size() > 1) mpi.end_job();
    return 1;
}
