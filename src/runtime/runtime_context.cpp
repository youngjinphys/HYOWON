#include "hyowon/runtime/runtime_context.hpp"

#include "hyowon/runtime/mpi_collective_stage.hpp"
#include "hyowon/runtime/mpi_string_broadcast.hpp"
#include "hyowon/runtime/thread_policy.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <locale>
#include <stdexcept>
#include <string>
#include <string_view>

#if defined(HYOWON_HAS_MPI) && defined(__linux__)
#include <sched.h>
#endif

#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/resource.h>
#include <thread>
#endif

#ifdef HYOWON_HAS_MPI
#include <mpi.h>
#endif

namespace hyowon {
namespace runtime {

RuntimeMemoryObservation RuntimeContext::observe_process_memory() const noexcept {
    RuntimeMemoryObservation observation;
#if defined(__linux__)
    try {
        std::ifstream status("/proc/self/status");
        if (!status) return observation;
        status.imbue(std::locale::classic());

        bool have_current = false;
        bool have_peak = false;
        std::uint64_t current_kib = 0;
        std::uint64_t peak_kib = 0;
        std::string key;
        while (status >> key) {
            if (key == "VmRSS:" || key == "VmHWM:") {
                std::uint64_t value_kib = 0;
                std::string unit;
                if (!(status >> value_kib >> unit) || unit != "kB") {
                    return RuntimeMemoryObservation{};
                }
                if (key == "VmRSS:") {
                    current_kib = value_kib;
                    have_current = true;
                } else {
                    peak_kib = value_kib;
                    have_peak = true;
                }
            }
            status.ignore(
                std::numeric_limits<std::streamsize>::max(), '\n');
        }
        constexpr std::uint64_t bytes_per_kib = 1024;
        if (!have_current || !have_peak) return RuntimeMemoryObservation{};
        observation.available = true;
        observation.current_rss_bytes = current_kib * bytes_per_kib;
        observation.peak_rss_bytes = peak_kib * bytes_per_kib;
    } catch (...) {
        return RuntimeMemoryObservation{};
    }
#elif defined(__APPLE__)
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    const kern_return_t info_status = task_info(
        mach_task_self(),
        MACH_TASK_BASIC_INFO,
        reinterpret_cast<task_info_t>(&info),
        &count);
    struct rusage usage{};
    const int usage_status = getrusage(RUSAGE_SELF, &usage);
    if (info_status != KERN_SUCCESS || usage_status != 0
        || usage.ru_maxrss < 0) {
        return RuntimeMemoryObservation{};
    }
    observation.available = true;
    observation.current_rss_bytes =
        static_cast<std::uint64_t>(info.resident_size);
    observation.peak_rss_bytes =
        static_cast<std::uint64_t>(usage.ru_maxrss);
    if (observation.peak_rss_bytes < observation.current_rss_bytes) {
        observation.peak_rss_bytes = observation.current_rss_bytes;
    }
#endif
    return observation;
}

#ifdef HYOWON_HAS_MPI
namespace {

// The ranks that share the memory of this one.
struct SharedMemoryDomain {
    int rank{0};
    int size{1};
    std::uint64_t visible_cpu_count{0};
    // The share of this rank in CPUs that all ranks of the domain may use, or 0.
    std::uint64_t thread_ceiling{0};
};

SharedMemoryDomain observe_shared_memory_domain() {
    SharedMemoryDomain result;
    MPI_Comm domain = MPI_COMM_NULL;
    MPI_Comm_split_type(
        MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &domain);
    MPI_Comm_rank(domain, &result.rank);
    MPI_Comm_size(domain, &result.size);
    int shared = 0;
#if defined(__linux__)
    // Room for 8192 CPUs, the most that Linux supports on x86-64. If one rank
    // cannot read its mask, the counts stay zero on all ranks of the domain.
    std::array<cpu_set_t, 8192 / CPU_SETSIZE> affinity{};
    constexpr int bytes = sizeof(affinity);
    int available = ::sched_getaffinity(0, bytes, affinity.data()) == 0;
    MPI_Allreduce(MPI_IN_PLACE, &available, 1, MPI_INT, MPI_MIN, domain);
    if (available) {
        result.visible_cpu_count = CPU_COUNT_S(bytes, affinity.data());
        auto first = affinity;
        MPI_Bcast(first.data(), bytes, MPI_BYTE, 0, domain);
        // Different masks mean that the launcher has placed the ranks. OpenMP
        // then sees the CPUs of this rank only.
        shared = CPU_EQUAL_S(bytes, affinity.data(), first.data());
        MPI_Allreduce(MPI_IN_PLACE, &shared, 1, MPI_INT, MPI_MIN, domain);
    }
#elif defined(__APPLE__)
    // macOS binds no process to CPUs, so the ranks of a node share them all.
    result.visible_cpu_count = std::thread::hardware_concurrency();
    shared = result.visible_cpu_count > 0;
#endif
    if (shared && result.size > 1) {
        result.thread_ceiling = std::max<std::uint64_t>(
            1, result.visible_cpu_count / static_cast<std::uint64_t>(result.size));
    }
    MPI_Comm_free(&domain);
    return result;
}

} // namespace
#endif

RuntimeContext::RuntimeContext(const config::RuntimeParams& params)
    : mpi_active_(params.mpi_enabled) {
    if (!mpi_active_) {
        thread_count_ = configure_host_threads(params.num_threads);
        topology_.effective_threads_min = topology_.effective_threads_max = thread_count_;
        return;
    }
#ifndef HYOWON_HAS_MPI
    throw std::invalid_argument(
        "runtime.mpi_enabled=true requires a build with MPI support");
#else
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
    MPI_Comm_size(MPI_COMM_WORLD, &size_);
    const SharedMemoryDomain domain = observe_shared_memory_domain();

    std::string library_version;
    run_mpi_stage(size_, "MPI runtime startup", [&] {
        thread_count_ = configure_host_threads(params.num_threads, domain.thread_ceiling);

        int length = 0;
        char library[MPI_MAX_LIBRARY_VERSION_STRING]{};
        MPI_Get_library_version(library, &length);
        // Only the name and the version, the text before the first comma or line
        // break: what follows can hold the account and the host on which the
        // library was built.
        const std::string_view version(library, static_cast<std::size_t>(length));
        library_version = version.substr(0, version.find_first_of(std::string_view(",\n\r\0", 4)));
    });
#if defined(HYOWON_HAS_FFTW_MPI) && defined(HYOWON_HAS_FFTW_THREADS)
    require_same_text_on_all_ranks(
        std::to_string(thread_count_), size_,
        "FFTW-MPI needs the same number of OpenMP threads on every rank");
#endif

    // The minima as maxima of negated values.
    std::array<std::int64_t, 8> extremes{};
    const std::array<std::int64_t, 4> own{
        domain.size, static_cast<std::int64_t>(thread_count_),
        static_cast<std::int64_t>(domain.visible_cpu_count),
        static_cast<std::int64_t>(domain.thread_ceiling)};
    for (std::size_t i = 0; i < own.size(); ++i) {
        extremes[2 * i] = -own[i];
        extremes[2 * i + 1] = own[i];
    }
    MPI_Allreduce(MPI_IN_PLACE, extremes.data(), static_cast<int>(extremes.size()),
                  MPI_INT64_T, MPI_MAX, MPI_COMM_WORLD);
    const std::string root_version = broadcast_string_collective(
        library_version, size_, "MPI library version");
    std::array<std::uint64_t, 3> counts{
        domain.rank == 0 ? 1U : 0U, domain.thread_ceiling != 0 ? 1U : 0U,
        library_version != root_version ? 1U : 0U};
    MPI_Allreduce(MPI_IN_PLACE, counts.data(), static_cast<int>(counts.size()),
                  MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
    const auto minimum = [&](std::size_t i) { return static_cast<std::uint64_t>(-extremes[2 * i]); };
    const auto maximum = [&](std::size_t i) { return static_cast<std::uint64_t>(extremes[2 * i + 1]); };
    topology_ = {
        .rank_count = static_cast<std::uint64_t>(size_),
        .shared_memory_domain_count = counts[0],
        .local_size_min = minimum(0),
        .local_size_max = maximum(0),
        .effective_threads_min = minimum(1),
        .effective_threads_max = maximum(1),
        .visible_cpu_count_min = minimum(2),
        .visible_cpu_count_max = maximum(2),
        .automatic_thread_ceiling_min = minimum(3),
        .automatic_thread_ceiling_max = maximum(3),
        .shared_unbound_affinity_rank_count = counts[1],
        .mpi_library_version = root_version,
        .mpi_library_version_uniform = counts[2] == 0};
#endif
}

} // namespace runtime
} // namespace hyowon
