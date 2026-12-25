// Exact sign of a sum of a few binary64 products.
#pragma once

#include "hyowon/core/exact_binary64_norm.hpp"
#include "hyowon/core/portable_bit_cast.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace hyowon::math {

struct ExactBinary64ProductTerm {
    std::array<double, 5> factors{};
    std::size_t factor_count{0};
};

namespace detail {

using namespace core::detail;

// The binary64 value nearest to an exact number in [lower, upper], ties to
// even. compare(a, b) is the sign of that number minus the exact (a + b) / 2.
// The search goes from `seed` through adjacent values.
template <class Compare>
double nearest_binary64(
    double seed, double lower, double upper, const Compare& compare) {
    double value = std::clamp(seed, lower, upper);
    const auto step_towards = [&](double end, int side) {
        for (;;) {
            const double next = std::nextafter(value, end);
            const int sign = compare(value, next) * side;
            const bool odd = core::portable_bit_cast<std::uint64_t>(value) & 1U;
            if (next == value || sign < 0 || (sign == 0 && !odd)) return;
            value = next;
        }
    };
    step_towards(upper, 1);
    step_towards(lower, -1);
    return value;
}

} // namespace detail

inline int exact_binary64_product_sum_sign(
    std::span<const ExactBinary64ProductTerm> terms) {
    // With unit 2^(-1074*5), a finite product of at most five binary64 factors is
    // smaller than 2^(2098*5) units; the limbs hold the sum of 2^64 of them.
    constexpr std::size_t limbs = 166;
    detail::Limbs<limbs> positive{};
    detail::Limbs<limbs> negative{};
    for (const auto& term : terms) {
        bool product_negative = false;
        int shift = 1074 * 5;
        std::array<std::uint64_t, 5> product{1U};
        for (std::size_t factor = 0; factor < term.factor_count; ++factor) {
            const auto decoded = detail::decode_binary64(term.factors[factor]);
            product_negative ^= decoded.negative;
            shift += decoded.exponent;
            std::uint64_t carry = 0;
            for (std::uint64_t& limb : product) {
                const auto wide = core::detail::exact_norm_multiply_u64(
                    limb, decoded.significand);
                limb = wide.low + carry;
                carry = wide.high + (limb < carry ? 1U : 0U);
            }
        }
        for (const std::uint64_t limb : product) {
            detail::add_shifted(
                product_negative ? negative : positive,
                limb,
                static_cast<std::size_t>(shift));
            shift += 64;
        }
    }
    return detail::compare(positive, negative);
}

} // namespace hyowon::math
