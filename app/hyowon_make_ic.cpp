#include "hyowon/build_info.hpp"
#include "hyowon/config/config_loader.hpp"
#include "hyowon/cosmology/cosmology_model.hpp"
#include "hyowon/ic/initial_conditions.hpp"
#include "hyowon/io/durable_publication.hpp"
#include "hyowon/io/hdf5_handle.hpp"
#include "hyowon/io/snapshot_io.hpp"
#include "hyowon/runtime/runtime_context.hpp"

#include <exception>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

constexpr std::string_view usage_arguments =
    " <config.toml> --output <initial_conditions.hdf5> "
    "[--evidence <initial_conditions.json>] [--overwrite]";

struct Options {
    std::string config_path;
    std::string output_path;
    std::string evidence_path;
    bool overwrite{false};
};

void require_output_admissible(
    const std::filesystem::path& path,
    const char* role,
    bool overwrite) {
    const auto type = std::filesystem::symlink_status(path).type();
    if (type == std::filesystem::file_type::not_found) return;
    if (type != std::filesystem::file_type::regular) {
        throw std::runtime_error(
            std::string("Existing ") + role
            + " is not a regular non-symlink file: '"
            + path.string() + "'");
    }
    if (!overwrite) {
        throw std::runtime_error(
            std::string(role)
            + " already exists; pass --overwrite to replace it: '"
            + path.string() + "'");
    }
}

// Whether both name one file, also through a link or as two hard links.
bool paths_alias(
    const std::filesystem::path& lhs,
    const std::filesystem::path& rhs) {
    namespace fs = std::filesystem;
    const auto resolved = [](const fs::path& path) {
        return fs::weakly_canonical(fs::absolute(path));
    };
    return resolved(lhs) == resolved(rhs)
        || (fs::exists(lhs) && fs::exists(rhs) && fs::equivalent(lhs, rhs));
}

void require_destination_distinct_from_input(
    const std::filesystem::path& destination,
    const char* destination_role,
    const std::filesystem::path& input,
    const char* input_role) {
    if (paths_alias(destination, input)) {
        throw std::invalid_argument(
            std::string(destination_role) + " must not alias " + input_role
            + ": '" + destination.string() + "'");
    }
}

Options parse_options(int argc, char** argv) {
    if (argc < 2) {
        throw std::invalid_argument("Usage: hyowon_make_ic" + std::string(usage_arguments));
    }

    Options options;
    options.config_path = argv[1];
    for (int index = 2; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--overwrite") {
            if (options.overwrite) {
                throw std::invalid_argument(
                    "--overwrite may be specified only once");
            }
            options.overwrite = true;
            continue;
        }
        if (argument != "--output" && argument != "--evidence") {
            throw std::invalid_argument(
                "Unknown hyowon_make_ic option: " + argument);
        }
        // "name/" would name a directory.
        if (index + 1 >= argc
            || std::filesystem::path(argv[index + 1]).filename().empty()) {
            throw std::invalid_argument(argument + " requires a file path");
        }
        std::string& destination = argument == "--output"
            ? options.output_path : options.evidence_path;
        if (!destination.empty()) {
            throw std::invalid_argument(argument + " may be specified only once");
        }
        destination = argv[++index];
    }
    if (options.output_path.empty()) {
        throw std::invalid_argument("hyowon_make_ic requires --output <path>");
    }
    return options;
}

} // namespace

int main(int argc, char** argv) {
    if (hyowon::build_info::write_version_if_requested(argc, argv, std::cout)) {
        return std::cout ? 0 : 1;
    }
    using namespace hyowon;

    if (argc == 2
        && (std::string_view(argv[1]) == "--help"
            || std::string_view(argv[1]) == "-h")) {
        std::cout
            << "Usage: " << argv[0] << usage_arguments << '\n'
            << "  --version  Print build-time source identity without starting a run.\n";
        return 0;
    }

    try {
        // Before any other HDF5 call (see io::prepare_hdf5_library).
        io::prepare_hdf5_library();
        const Options options = parse_options(argc, argv);
        const config::SimulationParameters config =
            config::ConfigLoader::load_with_identity(options.config_path);
        if (config.get_ic().mode != "generate") {
            throw std::invalid_argument(
                "hyowon_make_ic accepts only ic.mode='generate'; a run can use the snapshot itself");
        }
        if (config.get_runtime().mpi_enabled) {
            throw std::invalid_argument(
                "hyowon_make_ic runs as one process: set runtime.mpi_enabled = false");
        }

        const std::filesystem::path output(options.output_path);
        const std::filesystem::path evidence_path(options.evidence_path);
        std::vector<std::pair<std::filesystem::path, const char*>> outputs{{output, "IC output"}};
        if (!evidence_path.empty()) outputs.emplace_back(evidence_path, "IC evidence output");

        // --overwrite may replace an output, never an input of the run.
        // Existing files are compared as file objects too, so that a hard link
        // is found.
        for (const auto& [path, role] : outputs) {
            require_destination_distinct_from_input(
                path, role, options.config_path, "the source config");
            require_destination_distinct_from_input(
                path, role, config.get_ic().power_spectrum_file, "the linear power spectrum");
        }
        if (!evidence_path.empty() && paths_alias(output, evidence_path)) {
            throw std::invalid_argument(
                "--output and --evidence must name distinct filesystem objects");
        }
        for (const auto& [path, role] : outputs) {
            if (path.has_parent_path()) io::create_directories_durable(path.parent_path());
        }
        for (const auto& [path, role] : outputs) {
            require_output_admissible(path, role, options.overwrite);
        }

        const runtime::RuntimeContext runtime_context(config.get_runtime());
        core::ParticleStore particles;
        const std::string generated_evidence = ic::InitialConditions::generate(
            config, cosmology::CosmologyModel(config.get_cosmology()), particles);

        const core::Real a_start =
            1.0 / (1.0 + config.get_time().z_start);

        // With --overwrite remove the old evidence before the snapshot is
        // replaced: a failure can then leave no evidence, but never that of
        // another snapshot.
        if (options.overwrite && !options.evidence_path.empty()
            && std::filesystem::remove(evidence_path)) {
            io::sync_path(evidence_path.has_parent_path()
                ? evidence_path.parent_path() : std::filesystem::path{"."});
        }

        std::string snapshot_sha256;
        io::write_snapshot(
            config,
            particles,
            a_start,
            output,
            options.overwrite
                ? io::ExistingOutput::Replace
                : io::ExistingOutput::Refuse,
            &snapshot_sha256);

        std::cout << "Wrote initial-condition snapshot: "
                  << output << "\n"
                  << "  particles: " << particles.num_owned_particles() << "\n"
                  << "  a_start: " << a_start << "\n"
                  << "  source: " << build_info::SOURCE_COMMIT
                  << " (" << build_info::SOURCE_STATE << ")\n"
                  << "  source_digest: " << build_info::SOURCE_DIGEST << "\n"
                  << "  config_file_sha256: " << config.config_file_sha256() << "\n"
                  << "  effective_config_sha256: " << config.effective_config_sha256() << "\n"
                  << "  native_snapshot_object_sha256: "
                  << snapshot_sha256 << "\n";

        if (!options.evidence_path.empty()) {
            std::ostringstream evidence_json;
            // A failed insertion must not leave a truncated text.
            evidence_json.exceptions(std::ios::badbit | std::ios::failbit);
            evidence_json
                << "{\n"
                << "  \"product_kind\": \"generated_ic_export_evidence\",\n"
                << "  \"build_source_commit\": \""
                << build_info::SOURCE_COMMIT << "\",\n"
                << "  \"build_source_tree\": \""
                << build_info::SOURCE_TREE << "\",\n"
                << "  \"build_source_state\": \""
                << build_info::SOURCE_STATE << "\",\n"
                << "  \"build_source_digest\": \""
                << build_info::SOURCE_DIGEST << "\",\n"
                << "  \"config_file_sha256\": \"" << config.config_file_sha256() << "\",\n"
                << "  \"effective_config_sha256\": \"" << config.effective_config_sha256() << "\",\n"
                << "  \"native_snapshot_object_sha256\": \""
                << snapshot_sha256 << "\",\n"
                << "  \"realised_initial_conditions\": "
                << generated_evidence << "\n"
                << "}\n";

            // The name must be free: of two programs that write it at once, one
            // fails.
            io::publish_text(
                evidence_path,
                evidence_json.str(),
                "generated IC export evidence");
            std::cout << "Wrote generated initial-condition evidence: "
                      << evidence_path << "\n";
        }
    } catch (const std::exception& error) {
        std::cerr << "hyowon_make_ic failed: " << error.what() << "\n";
        return 1;
    }
    return 0;
}
