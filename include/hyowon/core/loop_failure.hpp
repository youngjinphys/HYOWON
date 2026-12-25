#pragma once

#include <atomic>
#include <cstddef>
#include <exception>
#include <limits>
#include <mutex>

namespace hyowon::core {

// An exception must not leave an OpenMP loop. Each iteration runs its body
// through run(); after the loop, rethrow() throws the exception of the lowest
// index that failed, which is the one that a serial loop reports. Iterations
// above a failed index may be skipped.
class LoopFailure {
public:
    template <class Body>
    void run(std::size_t index, Body&& body) noexcept {
        if (index > first_.load(std::memory_order_relaxed)) return;
        try {
            body();
        } catch (...) {
            const std::lock_guard lock(mutex_);
            if (index >= first_.load(std::memory_order_relaxed)) return;
            first_.store(index, std::memory_order_relaxed);
            exception_ = std::current_exception();
        }
    }

    void rethrow() const {
        if (exception_) std::rethrow_exception(exception_);
    }

private:
    std::atomic<std::size_t> first_{std::numeric_limits<std::size_t>::max()};
    std::mutex mutex_;
    std::exception_ptr exception_;
};

} // namespace hyowon::core
