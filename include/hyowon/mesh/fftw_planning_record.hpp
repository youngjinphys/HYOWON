#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace hyowon::mesh {

// How the transforms of one mesh were planned. Metadata products list the
// records of all plans that the process has made.
struct FftwPlanningRecord {
    std::string backend;
    std::string planner_flags;
    std::size_t grid_size{0};
    int thread_count{1};
    std::size_t mpi_rank_count{1};
    std::string fftw_version;
    std::string fftw_libraries_sha256;
    // First line of FFTW's wisdom format: its hash of the solvers that it uses
    // here, which depend on the processor and on the initialized extensions.
    // Empty for FFTW-MPI, whose ranks may run on different processors.
    std::string planner_configuration;
    // Hash of the printed plans. Empty for FFTW-MPI.
    std::string plan_representation_sha256;
    // Wisdom file and its hash. Empty without HYOWON_FFTW_WISDOM_DIRECTORY.
    std::string wisdom_path;
    std::string wisdom_sha256;
    std::string wisdom_publication_outcome{"not_requested"};
};

// The records in the order of planning.
std::vector<FftwPlanningRecord>& fftw_planning_records();

} // namespace hyowon::mesh
