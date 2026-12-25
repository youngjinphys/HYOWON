#pragma once

#include "hyowon/config/simulation_parameters.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace hyowon {
namespace runtime {

// The execution as observed at start-up, over all ranks. A CPU count or thread
// ceiling that does not exist is zero.
struct RuntimeTopologyDiagnostics {
    std::uint64_t rank_count{1};
    std::uint64_t shared_memory_domain_count{1};
    std::uint64_t local_size_min{1};
    std::uint64_t local_size_max{1};
    std::uint64_t effective_threads_min{1};
    std::uint64_t effective_threads_max{1};
    std::uint64_t visible_cpu_count_min{0};
    std::uint64_t visible_cpu_count_max{0};
    std::uint64_t automatic_thread_ceiling_min{0};
    std::uint64_t automatic_thread_ceiling_max{0};
    std::uint64_t shared_unbound_affinity_rank_count{0};
    std::string mpi_library_version; // of rank 0; empty without MPI
    bool mpi_library_version_uniform{true};
};

// Local process-memory telemetry; unavailable platforms report available=false.
struct RuntimeMemoryObservation {
    bool available{false};
    std::uint64_t current_rss_bytes{0};
    std::uint64_t peak_rss_bytes{0};
};

// The process-wide runtime state. An executable creates one and passes it on.
class RuntimeContext {
public:
    explicit RuntimeContext(const config::RuntimeParams& params);

    int rank() const noexcept { return rank_; }
    int size() const noexcept { return size_; }
    std::size_t thread_count() const noexcept { return thread_count_; }
    bool mpi_active() const noexcept { return mpi_active_; }
    const RuntimeTopologyDiagnostics& topology() const noexcept { return topology_; }

    // Non-collective telemetry; observation failure never fails the run.
    RuntimeMemoryObservation observe_process_memory() const noexcept;

private:
    std::size_t thread_count_{1};
    bool mpi_active_{false};
    int rank_{0};
    int size_{1};
    RuntimeTopologyDiagnostics topology_;
};

} // namespace runtime
} // namespace hyowon
