#include "nbody_analyze_pipeline.hpp"

#include "hyowon/analysis/analysis_request.hpp"
#include "hyowon/build_info.hpp"
#include "hyowon/io/durable_publication.hpp"
#include "hyowon/io/hdf5_handle.hpp"
#include "hyowon/runtime/thread_policy.hpp"

#include <exception>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

int entry_main(int argc, char** argv) {
    if (hyowon::build_info::write_version_if_requested(argc, argv, std::cout)) {
        return std::cout ? 0 : 1;
    }
    if (argc == 2
        && (std::string_view(argv[1]) == "--help"
            || std::string_view(argv[1]) == "-h")) {
        std::cout << hyowon::analysis::analysis_request_usage()
                  << "\n  --version  Print build-time source identity without running analysis.\n";
        return 0;
    }

    // Before any other HDF5 call (see io::prepare_hdf5_library).
    hyowon::io::prepare_hdf5_library();

    const std::vector<std::string> arguments(argv, argv + argc);
    auto request = hyowon::analysis::parse_analysis_request(arguments);
    hyowon::runtime::configure_host_threads(
        request.resource_policy.requested_threads);
    hyowon::io::DurablePublication output_directory(
        request.output_directory, "analysis output directory",
        hyowon::io::ExistingOutput::Refuse, hyowon::io::DurablePublication::Kind::Directory);
    hyowon::io::publish_text(
        output_directory.staging_path() / "analysis_build_provenance.json",
        hyowon::build_info::provenance_json("analysis_build_provenance"),
        "analysis build provenance");
    hyowon::app::nbody_analyze::run_pipeline(
        request, output_directory.staging_path());
    output_directory.publish();
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return entry_main(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "hyowon_analyze fatal: " << error.what() << '\n';
        return 1;
    }
}
