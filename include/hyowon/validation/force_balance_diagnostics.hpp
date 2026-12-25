// Internal-force residual
//
//   R_F = |sum_i m_i a_i| / sum_i m_i |a_i|.
//
// Symmetric pair forces give R_F = 0; a one-sided approximate tree need not.
#pragma once

#include "hyowon/core/types.hpp"
#include "hyowon/math/deterministic_sum.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <vector>

namespace hyowon::validation {

// Net force (x, y, z) and the sum of the force magnitudes. Parts are added
// before the ratio is formed: residuals of parts cannot be combined.
using ForceSums = std::array<long double, 4>;

inline ForceSums add_force_sums(std::span<const ForceSums> parts) {
    std::array<math::CompensatedSum, 4> sum;
    for (const ForceSums& part : parts) {
        for (std::size_t k = 0; k < sum.size(); ++k) sum[k].add(part[k]);
    }
    return {sum[0].value(), sum[1].value(), sum[2].value(), sum[3].value()};
}

// Fixed blocks, added in order, make the sums independent of the thread count.
template <class MassAt>
ForceSums force_sums(
    const MassAt& mass_at,
    std::span<const core::Real> acceleration_x,
    std::span<const core::Real> acceleration_y,
    std::span<const core::Real> acceleration_z) {
    constexpr std::size_t block_size = 4096;
    const std::size_t count = acceleration_x.size();
    std::vector<ForceSums> blocks((count + block_size - 1) / block_size);
#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel for schedule(static) if(blocks.size() > 1)
#endif
    for (std::size_t block = 0; block < blocks.size(); ++block) {
        std::array<math::CompensatedSum, 4> sum;
        const std::size_t end = std::min(count, (block + 1) * block_size);
        for (std::size_t i = block * block_size; i < end; ++i) {
            const long double mass = mass_at(i);
            const long double fx = mass * acceleration_x[i];
            const long double fy = mass * acceleration_y[i];
            const long double fz = mass * acceleration_z[i];
            const ForceSums term{fx, fy, fz, core::scale_safe_norm3(fx, fy, fz)};
            for (std::size_t k = 0; k < sum.size(); ++k) sum[k].add(term[k]);
        }
        for (std::size_t k = 0; k < sum.size(); ++k) blocks[block][k] = sum[k].value();
    }
    return add_force_sums(blocks);
}

inline core::Real force_balance_residual(const ForceSums& sums) {
    if (sums[3] == 0.0L) return 0.0;
    return static_cast<core::Real>(
        core::scale_safe_norm3(sums[0], sums[1], sums[2]) / sums[3]);
}

} // namespace hyowon::validation
