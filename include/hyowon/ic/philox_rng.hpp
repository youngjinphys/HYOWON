#pragma once

#include "hyowon/core/types.hpp"

#include <cstdint>
#include <utility>

namespace hyowon::ic::rng {

// Random numbers addressed by a key, a mode and a stream, from the Random123
// generator Philox4x32 with ten rounds. Every use has a stream of its own.
inline constexpr std::uint32_t STREAM_GAUSSIAN_FOURIER = 0U;
inline constexpr std::uint32_t STREAM_FIXED_PHASE = 1U;

// Two uniforms in (0,1) from one block: 53 addressed bits j map to j*2^-53,
// except j=0 maps to 2^-54.
std::pair<core::Real, core::Real> uniform_pair_open01(
    std::uint64_t key,
    std::int32_t kx,
    std::int32_t ky,
    std::int32_t kz,
    std::uint32_t stream) noexcept;

// Two normal deviates from these uniforms by Box-Muller.
std::pair<core::Real, core::Real> normal_pair(
    std::uint64_t key,
    std::int32_t kx,
    std::int32_t ky,
    std::int32_t kz,
    std::uint32_t stream) noexcept;

} // namespace hyowon::ic::rng
