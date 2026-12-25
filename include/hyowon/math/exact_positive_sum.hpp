// Order- and partition-independent exact accumulation for non-negative FP64.
//
// Every finite binary64 value is represented as an integer multiple of the
// smallest subnormal, 2^-1074. Thirty-four 64-bit limbs cover the largest
// possible sum of at most UINT64_MAX finite binary64 terms:
//   highest input bit 2097 + at most 64 count bits = highest sum bit 2161,
// while 34 limbs provide bits [0,2175]. Integer addition is exact and
// associative; value() performs the only binary64 rounding, using
// round-to-nearest, ties-to-even.
#pragma once

#include "hyowon/math/exact_binary64_product_sum.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace hyowon::math {

// The terms must be finite and non-negative.
class ExactPositiveDoubleSum {
public:
    static constexpr std::size_t limb_count = 34;

    void add(double value) {
        const auto decoded = detail::decode_binary64(value);
        detail::add_shifted(
            limbs_, decoded.significand,
            static_cast<std::size_t>(decoded.exponent - unit_exponent));
    }

    void add_repeated(double value, std::uint64_t repetitions) {
        const auto decoded = detail::decode_binary64(value);
        const auto product = core::detail::exact_norm_multiply_u64(
            decoded.significand, repetitions);
        const auto shift =
            static_cast<std::size_t>(decoded.exponent - unit_exponent);
        detail::add_shifted(limbs_, product.low, shift);
        detail::add_shifted(limbs_, product.high, shift + 64U);
    }

    void combine(std::span<const std::uint64_t, limb_count> limbs) {
        for (std::size_t index = 0; index < limb_count; ++index) {
            detail::add_shifted(limbs_, limbs[index], 64U * index);
        }
    }

    double value() const {
        const auto rounded = detail::round_to_binary64_grid(limbs_, unit_exponent);
        return std::ldexp(static_cast<double>(rounded.significand), rounded.exponent);
    }

    // Logarithm of the sum rounded to 53 bits; the sum must be positive.
    long double log_value() const {
        const auto rounded = detail::round_to_binary64_grid(limbs_, unit_exponent);
        return std::log(std::ldexp(
            static_cast<long double>(rounded.significand), rounded.exponent));
    }

    std::span<const std::uint64_t, limb_count> limbs() const noexcept {
        return limbs_;
    }

private:
    static constexpr int unit_exponent = -1074;

    detail::Limbs<limb_count> limbs_{};
};

} // namespace hyowon::math
