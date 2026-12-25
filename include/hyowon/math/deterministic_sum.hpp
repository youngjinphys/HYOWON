// Fixed block partition and reduction order make these sums independent of
// OpenMP team size; block and final sums use Neumaier compensation.
#pragma once

#include "hyowon/core/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <vector>

namespace hyowon::math {

// One step of a Neumaier compensated sum; the result is sum + compensation.
template <std::floating_point Value>
void neumaier_add(Value value, Value& sum, Value& compensation) noexcept {
    const Value updated = sum + value;
    if (std::abs(sum) >= std::abs(value)) {
        compensation += (sum - updated) + value;
    } else {
        compensation += (value - updated) + sum;
    }
    sum = updated;
}

// Neumaier compensated long double sum.
struct CompensatedSum {
    long double sum{0.0L};
    long double compensation{0.0L};

    void add(long double term) noexcept {
        neumaier_add(term, sum, compensation);
        // Opposite parts are dropped; they would only add rounding errors.
        if (value() == 0.0L) sum = compensation = 0.0L;
    }
    void add(const CompensatedSum& other) noexcept {
        add(other.sum);
        add(other.compensation);
    }
    long double value() const noexcept { return sum + compensation; }
};

// `term` runs inside an OpenMP loop and must not throw.
template <typename Term>
core::Accum deterministic_blocked_sum(
    std::size_t count,
    const Term& term,
    std::size_t block_size = 4096) {
    if (count == 0) return core::Accum{0.0};

    const std::size_t block_count = 1 + (count - 1) / block_size;
    // Keep the low part separate through the final merge: it may dominate
    // after cancellation between blocks. Local storage permits nested sums.
    std::vector<std::array<core::Accum, 2>> partials(block_count);

#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel for schedule(static) if(block_count > 1)
#endif
    for (std::size_t block = 0; block < block_count; ++block) {
        const std::size_t begin = block * block_size;
        const std::size_t end = begin + std::min(block_size, count - begin);
        core::Accum sum = 0.0;
        core::Accum compensation = 0.0;
        for (std::size_t index = begin; index < end; ++index) {
            neumaier_add(
                static_cast<core::Accum>(term(index)),
                sum,
                compensation);
        }
        partials[block] = {sum, compensation};
    }

    core::Accum total = 0.0;
    core::Accum compensation = 0.0;
    for (const auto& partial : partials) {
        neumaier_add(partial[0], total, compensation);
        neumaier_add(partial[1], total, compensation);
    }
    return total + compensation;
}

} // namespace hyowon::math
