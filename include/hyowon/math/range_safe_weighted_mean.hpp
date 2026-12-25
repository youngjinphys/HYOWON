#pragma once

#include "hyowon/core/types.hpp"
#include "hyowon/math/exact_binary64_product_sum.hpp"
#include "hyowon/math/exact_positive_sum.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace hyowon::math {
namespace detail {

#if defined(__SIZEOF_INT128__)
__extension__ typedef unsigned __int128 MeanUnsigned128;
#endif

// N / D * 2^-1075 rounded to nearest binary64 from the leading 64 bits of
// each operand, where those bits decide it; false leaves it to the exact
// search. N and D are nonzero.
//
// With Nt and Dt the leading 64 bits of N and D (each in [2^63, 2^64)),
// N lies in [Nt, Nt + 1) * 2^nl and D in [Dt, Dt + 1) * 2^dl, where nl and dl
// are the positions of the lowest bits kept. So Q = (N / D) * 2^(64 - nl + dl)
// lies above Nt 2^64 / (Dt + 1) and below (Nt + 1) 2^64 / Dt. For
// q = floor(Nt 2^64 / Dt) that is the open interval (q - 4, q + 3), since
// Nt 2^64 / (Dt (Dt + 1)) < 4 and 2^64 / Dt <= 2. The 53-bit rounding
// midpoints are integers on this scale. If q - 4 and q + 3 round half up to
// the same significand, no midpoint lies in (q - 4, q + 3], so Q rounds to
// it under ties to even as well; an exact tie is never decided here. A result
// that may leave its binade, or would be subnormal or overflow, goes to the
// search.
template <std::size_t NumeratorLimbs, std::size_t DenominatorLimbs>
bool leading_word_rounded_mean(
    const Limbs<NumeratorLimbs>& numerator,
    const Limbs<DenominatorLimbs>& denominator,
    double& rounded) noexcept {
#if defined(__SIZEOF_INT128__)
    using Unsigned128 = MeanUnsigned128;
    const std::size_t numerator_bits = bit_length(numerator);
    const std::size_t denominator_bits = bit_length(denominator);
    if (numerator_bits == 0 || denominator_bits == 0) return false;
    const auto leading_word = [](const auto& value, std::size_t bits) {
        return bits >= 64U ? extract_u64(value, bits - 64U) : value[0] << (64U - bits);
    };
    const std::uint64_t numerator_word = leading_word(numerator, numerator_bits);
    const std::uint64_t denominator_word = leading_word(denominator, denominator_bits);

    const Unsigned128 quotient =
        (static_cast<Unsigned128>(numerator_word) << 64U) / denominator_word;
    const Unsigned128 lower = quotient - 4U;
    const Unsigned128 upper = quotient + 3U;
    const Unsigned128 binade = static_cast<Unsigned128>(1U) << 64U;
    unsigned int shift = 0;
    if (upper <= binade) {
        shift = 64U - 53U;
    } else if (lower >= binade) {
        shift = 65U - 53U;
    } else {
        return false;
    }
    const Unsigned128 half = static_cast<Unsigned128>(1U) << (shift - 1U);
    const Unsigned128 rounded_lower = (lower + half) >> shift;
    if (rounded_lower != ((upper + half) >> shift)) return false;

    std::uint64_t significand = static_cast<std::uint64_t>(rounded_lower);
    long long exponent = static_cast<long long>(numerator_bits)
        - static_cast<long long>(denominator_bits)
        + static_cast<long long>(shift) - 64 - 1075;
    if (significand == (std::uint64_t{1} << 53U)) {
        significand >>= 1U;
        ++exponent;
    }
    // significand * 2^exponent with significand in [2^52, 2^53).
    if (exponent + 52 < std::numeric_limits<double>::min_exponent - 1
        || exponent + 52 > std::numeric_limits<double>::max_exponent - 1) {
        return false;
    }
    rounded = std::ldexp(static_cast<double>(significand), static_cast<int>(exponent));
    return true;
#else
    static_cast<void>(numerator);
    static_cast<void>(denominator);
    static_cast<void>(rounded);
    return false;
#endif
}

} // namespace detail

// Mean of value_at(i) with the weights weight_at(i) > 0 over i < count. The
// exact quotient of the two sums is rounded once to the nearest binary64
// value, ties to even. `weight_sum` must hold exactly these weights.
// `leading_words` = false skips the leading-word quotient and always runs the
// exact search, for tests that compare the two.
template <typename ValueAt, typename WeightAt>
core::Real range_safe_weighted_mean(
    std::size_t count,
    const ValueAt& value_at,
    const WeightAt& weight_at,
    const ExactPositiveDoubleSum& weight_sum,
    bool leading_words = true) {
    // Twice the sums of weight * |value| in units of 2^-2148: below 2^4262.
    detail::Limbs<68> positive{};
    detail::Limbs<68> negative{};
    for (std::size_t index = 0; index < count; ++index) {
        const auto value = detail::decode_binary64(value_at(index));
        const auto weight = detail::decode_binary64(weight_at(index));
        const auto product = core::detail::exact_norm_multiply_u64(
            value.significand, weight.significand);
        const auto shift = static_cast<std::size_t>(
            value.exponent + weight.exponent + 2148 + 1);
        auto& target = value.negative ? negative : positive;
        detail::add_shifted(target, product.low, shift);
        detail::add_shifted(target, product.high, shift + 64U);
    }
    const int ordering = detail::compare(positive, negative);
    if (ordering == 0) return 0.0;
    const auto numerator = ordering > 0
        ? detail::subtract(positive, negative)
        : detail::subtract(negative, positive);
    detail::Limbs<ExactPositiveDoubleSum::limb_count> denominator{};
    const auto weights = weight_sum.limbs();
    std::copy(weights.begin(), weights.end(), denominator.begin());
    if (core::Real fast = 0.0;
        leading_words && detail::leading_word_rounded_mean(numerator, denominator, fast)) {
        return ordering > 0 ? fast : -fast;
    }

    // Sign of numerator / denominator - (a + b) on the scale of the mean.
    const auto compare_to_midpoint = [&](core::Real a, core::Real b) {
        detail::Limbs<68> product{};
        for (const core::Real term : {a, b}) {
            const auto factor = detail::decode_binary64(term);
            auto shift = static_cast<std::size_t>(factor.exponent + 1074);
            for (const std::uint64_t limb : denominator) {
                const auto wide = core::detail::exact_norm_multiply_u64(
                    limb, factor.significand);
                detail::add_shifted(product, wide.low, shift);
                shift += 64U;
                detail::add_shifted(product, wide.high, shift);
            }
        }
        return detail::compare(numerator, product);
    };

    // The quotient of the leading 64 bits is within a few units of the result.
    const auto excess_bits = [](const auto& limbs) {
        return std::max<std::size_t>(detail::bit_length(limbs), 64U) - 64U;
    };
    const std::size_t numerator_shift = excess_bits(numerator);
    const std::size_t denominator_shift = excess_bits(denominator);
    const long double seed = std::ldexp(
        static_cast<long double>(detail::extract_u64(numerator, numerator_shift))
            / static_cast<long double>(
                detail::extract_u64(denominator, denominator_shift)),
        static_cast<int>(numerator_shift) - static_cast<int>(denominator_shift)
            - 1075);
    const core::Real magnitude = detail::nearest_binary64(
        static_cast<core::Real>(seed), 0.0,
        std::numeric_limits<core::Real>::max(), compare_to_midpoint);
    return ordering > 0 ? magnitude : -magnitude;
}

} // namespace hyowon::math
