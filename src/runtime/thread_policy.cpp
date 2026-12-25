#include "hyowon/runtime/thread_policy.hpp"

#include "hyowon/core/types.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

#ifdef HYOWON_HAS_OPENMP
#include <omp.h>
#endif

namespace hyowon::runtime {
namespace {

// 1 + epsilon/4 and 1 + 3 epsilon/4, computed at run time, round to 1 and to
// 1 + epsilon only to nearest and with the full precision of Value.
template <typename Value>
bool rounds_to_nearest() noexcept {
    constexpr Value epsilon = std::numeric_limits<Value>::epsilon();
    volatile Value one = 1;
    volatile Value quarter = epsilon / 4;
    const Value lower = one + quarter;
    const Value upper = one + 3 * quarter;
    return lower == Value{1} && upper == Value{1} + epsilon;
}

bool keeps_subnormal_numbers() noexcept {
    volatile core::Real normal = std::numeric_limits<core::Real>::min();
    volatile core::Real subnormal = normal / 2;
    const core::Real restored = subnormal * 2;
    return restored == normal;
}

// The state belongs to a thread. A library built with fast-math can change it
// when it is loaded.
bool standard_floating_point() noexcept {
    return rounds_to_nearest<core::Real>() && rounds_to_nearest<long double>()
        && keeps_subnormal_numbers();
}

} // namespace

std::size_t host_parallel_worker_capacity(
    std::size_t independent_items) noexcept {
#ifdef HYOWON_HAS_OPENMP
    return std::clamp<std::size_t>(
        independent_items,
        1,
        static_cast<std::size_t>(std::max(1, omp_get_max_threads())));
#else
    (void)independent_items;
    return 1;
#endif
}

bool should_use_host_parallel_team(
    std::size_t independent_items) noexcept {
#ifdef HYOWON_HAS_OPENMP
    const std::size_t runtime_threads = static_cast<std::size_t>(
        std::max(1, omp_get_max_threads()));
    return runtime_threads > 1 && independent_items >= runtime_threads;
#else
    (void)independent_items;
    return false;
#endif
}

std::size_t configure_host_threads(
    std::size_t requested_threads,
    std::size_t automatic_capacity_ceiling) {
    std::size_t thread_count = 1;
#ifndef HYOWON_HAS_OPENMP
    (void)automatic_capacity_ceiling;
    if (requested_threads > 1) {
        throw std::invalid_argument(
            "More than one thread requires a build with OpenMP support");
    }
    const bool standard = standard_floating_point();
#else
    const auto limit = static_cast<std::size_t>(
        std::max(1, omp_get_thread_limit()));
    if (requested_threads == 0) {
        thread_count = std::min({
            static_cast<std::size_t>(std::max(1, omp_get_max_threads())),
            static_cast<std::size_t>(std::max(1, omp_get_num_procs())),
            limit});
        if (automatic_capacity_ceiling > 0) {
            thread_count = std::min(thread_count, automatic_capacity_ceiling);
        }
    } else {
        if (requested_threads > limit) {
            throw std::invalid_argument(
                std::to_string(requested_threads)
                + " threads are more than the OpenMP thread limit of "
                + std::to_string(limit));
        }
        thread_count = requested_threads;
    }

    const int requested = static_cast<int>(thread_count);
    omp_set_dynamic(0);
    // Kernels use the outer parallel level; nested teams can oversubscribe when
    // callbacks or FFT implementations also use threads.
    omp_set_max_active_levels(1);
    omp_set_num_threads(requested);

    int observed = 0;
    bool standard = true;
    #pragma omp parallel num_threads(requested) reduction(&&:standard)
    {
        standard = standard_floating_point();
        #pragma omp single
        observed = omp_get_num_threads();
    }
    if (observed != requested) {
        throw std::runtime_error(
            "OpenMP formed " + std::to_string(observed) + " threads instead of "
            + std::to_string(requested)
            + "; use fewer threads, or look for an external thread limit");
    }
#endif
    if (!standard) {
        throw std::runtime_error(
            "A thread does not round to nearest with full precision or replaces "
            "subnormal numbers by zero; a loaded library built with fast-math "
            "can cause this");
    }
    return thread_count;
}

} // namespace hyowon::runtime
