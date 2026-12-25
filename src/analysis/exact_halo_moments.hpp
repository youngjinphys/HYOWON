#pragma once

#include "hyowon/core/exact_binary64_norm.hpp"
#include "hyowon/core/particle_store.hpp"
#include "hyowon/math/periodic_box.hpp"

#include <boost/multiprecision/cpp_int.hpp>
#include <boost/multiprecision/integer.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <span>

namespace hyowon::analysis::moment_detail {

using Integer = boost::multiprecision::cpp_int;

// Count low zero bits in the common binary64 quantum 2^-1074.
inline int binary64_integer_low_bit(core::Real value) {
    const auto decoded = core::detail::decode_binary64(value);
    if (decoded.significand == 0) return std::numeric_limits<int>::max();
    return decoded.exponent + 1074 + std::countr_zero(decoded.significand);
}

inline Integer binary64_integer_units(core::Real value, int removed_bits) {
    const auto decoded = core::detail::decode_binary64(value);
    Integer result = decoded.significand;
    const int shift = decoded.exponent + 1074 - removed_bits;
    if (shift >= 0) result <<= shift;
    else result >>= -shift; // Only common, exactly zero low bits are removed.
    return decoded.negative ? -result : result;
}

struct Dyadic {
    Integer significand;
    int exponent;
};

inline Dyadic dyadic(core::Real value) {
    const auto decoded = core::detail::decode_binary64(value);
    Integer significand = decoded.significand;
    return {decoded.negative ? -significand : significand, decoded.exponent};
}

// Compare n*2^q with d without passing through a floating intermediate.
inline int compare_scaled(const Integer& n, const Integer& d, int q) {
    return q >= 0 ? Integer(n << q).compare(d)
                  : n.compare(Integer(d << -q));
}

// The binary64 value nearest to signed_n / d * 2^q with d > 0, or to the square
// root of this number, which must then not be negative; ties go to even.
inline core::Real round_moment(
    const Integer& signed_n, const Integer& d, int q, bool root = false) {
    const bool negative = signed_n < 0;
    const Integer n = negative ? -signed_n : signed_n;
    if (n == 0) return 0.0;

    int k = static_cast<int>(boost::multiprecision::msb(n))
          - static_cast<int>(boost::multiprecision::msb(d));
    if (compare_scaled(n, d, -k) < 0) --k;
    int exponent = k + q;
    if (root) {
        exponent = exponent >= 0 ? exponent / 2 : -((-exponent + 1) / 2);
    }
    const int grid = std::max(exponent - 52, -1074);
    Integer numerator = n;
    Integer denominator = d;
    const int shift = q - (root ? 2 * grid : grid);
    if (shift >= 0) numerator <<= shift;
    else denominator <<= -shift;
    Integer significand = numerator / denominator;
    int midpoint;
    if (root) {
        // floor(sqrt(N/D)) = floor(sqrt(floor(N/D))).
        significand = boost::multiprecision::sqrt(significand);
        const Integer twice_midpoint = 2 * significand + 1;
        midpoint = Integer(4 * numerator).compare(
            Integer(denominator * twice_midpoint * twice_midpoint));
    } else {
        midpoint = Integer(2 * (numerator % denominator)).compare(denominator);
    }
    if (midpoint > 0 || (midpoint == 0 && static_cast<bool>(significand & 1))) {
        ++significand;
    }
    const core::Real value = std::scalbn(significand.convert_to<core::Real>(), grid);
    return negative ? -value : value;
}

struct HaloMoments {
    Integer weight{0};
    std::array<Integer, 3> momentum{};
    std::array<Integer, 3> momentum_square{};
    std::array<Integer, 3> position{};
    std::array<Integer, 3> cross{};
    Integer radial_square{0};
    Integer max_radius_square{0};
    int mass_bits{1074};
    int momentum_bits{1074};
    int position_bits{1074};

    int mass_exponent() const { return mass_bits - 1074; }
    int momentum_exponent() const { return momentum_bits - 1074; }
    int position_exponent() const { return position_bits - 1074; }

    Integer variance_numerator(int axis) const {
        return weight * momentum_square[axis] - momentum[axis] * momentum[axis];
    }

    Integer angular_numerator(int axis) const {
        const int next = (axis + 1) % 3;
        const int last = (axis + 2) % 3;
        return weight * cross[axis]
            - (position[next] * momentum[last] - position[last] * momentum[next]);
    }

    Integer angular_norm_square() const {
        Integer sum = 0;
        for (int axis = 0; axis < 3; ++axis) {
            const Integer component = angular_numerator(axis);
            sum += component * component;
        }
        return sum;
    }
};

// Use common integer units in each vector, keeping the centered moment
// numerators exact before any conversion. Only FoF needs dispersions and radii.
template<bool WithDispersion>
HaloMoments collect_moments(
    const core::ParticleStore& particles,
    const core::Vec3& center,
    core::Real box_size,
    std::span<const std::size_t> members) {
    HaloMoments result;
    const auto momentum_at = [&](std::size_t index) {
        return core::Vec3{particles.get_momenta_x()[index],
                          particles.get_momenta_y()[index],
                          particles.get_momenta_z()[index]};
    };
    const auto vector_bits = [](int bits, const core::Vec3& value) {
        return std::min({bits, binary64_integer_low_bit(value.x),
            binary64_integer_low_bit(value.y), binary64_integer_low_bit(value.z)});
    };
    for (const std::size_t index : members) {
        const core::Vec3 displacement = math::minimum_image_displacement(
            center, particles.position(index), box_size);
        result.mass_bits = std::min(result.mass_bits, binary64_integer_low_bit(particles.mass_at(index)));
        result.momentum_bits = vector_bits(result.momentum_bits, momentum_at(index));
        result.position_bits = vector_bits(result.position_bits, displacement);
    }

    const auto vector_units = [](const core::Vec3& value, int bits) {
        return std::array<Integer, 3>{
            binary64_integer_units(value.x, bits),
            binary64_integer_units(value.y, bits),
            binary64_integer_units(value.z, bits)};
    };
    for (const std::size_t index : members) {
        const auto p = vector_units(momentum_at(index), result.momentum_bits);
        const auto r = vector_units(math::minimum_image_displacement(
            center, particles.position(index), box_size), result.position_bits);
        const Integer mass = binary64_integer_units(particles.mass_at(index), result.mass_bits);
        result.weight += mass;
        std::array<Integer, 3> weighted_p;
        for (int axis = 0; axis < 3; ++axis) {
            weighted_p[axis] = mass * p[axis];
            result.momentum[axis] += weighted_p[axis];
            result.position[axis] += mass * r[axis];
            if constexpr (WithDispersion) {
                result.momentum_square[axis] += weighted_p[axis] * p[axis];
            }
        }
        if constexpr (WithDispersion) {
            const Integer radius_square = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
            result.radial_square += mass * radius_square;
            result.max_radius_square = std::max(result.max_radius_square, radius_square);
        }
        for (int axis = 0; axis < 3; ++axis) {
            const int next = (axis + 1) % 3;
            const int last = (axis + 2) % 3;
            result.cross[axis] += r[next] * weighted_p[last] - r[last] * weighted_p[next];
        }
    }
    return result;
}

} // namespace hyowon::analysis::moment_detail
