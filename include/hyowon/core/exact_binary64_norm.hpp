// Exact integer arithmetic on IEEE-754 binary64 values, and the squared-norm
// comparisons that use it.
#pragma once

#include "hyowon/core/portable_bit_cast.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace hyowon::core::detail {

static_assert(std::numeric_limits<double>::is_iec559);
static_assert(std::numeric_limits<double>::radix == 2);
static_assert(std::numeric_limits<double>::digits == 53);
static_assert(std::numeric_limits<double>::max_exponent == 1024);
static_assert(std::numeric_limits<double>::min_exponent == -1021);
static_assert(sizeof(double) == sizeof(std::uint64_t));

struct ExactNormUInt128 {
    std::uint64_t high{0};
    std::uint64_t low{0};
};

// Positive dyadic value represented as mantissa * 2^exponent. The mantissa is
// correctly rounded to binary64 and normalized into [0.5, 1). The exponent is
// kept separately so a mathematically nonzero gap may remain usable even when
// its dimensional value would underflow or overflow a standalone double.
struct ExactBinary64PositiveDyadic {
    double mantissa{0.0};
    int exponent{0};
};

inline ExactNormUInt128 exact_norm_multiply_u64(
    std::uint64_t lhs,
    std::uint64_t rhs) noexcept {
    const std::uint64_t lhs_low = static_cast<std::uint32_t>(lhs);
    const std::uint64_t lhs_high = lhs >> 32U;
    const std::uint64_t rhs_low = static_cast<std::uint32_t>(rhs);
    const std::uint64_t rhs_high = rhs >> 32U;

    const std::uint64_t product_low_low = lhs_low * rhs_low;
    const std::uint64_t product_low_high = lhs_low * rhs_high;
    const std::uint64_t product_high_low = lhs_high * rhs_low;
    const std::uint64_t product_high_high = lhs_high * rhs_high;

    std::uint64_t low = product_low_low;
    std::uint64_t carry = 0;

    std::uint64_t previous = low;
    low += product_low_high << 32U;
    if (low < previous) ++carry;

    previous = low;
    low += product_high_low << 32U;
    if (low < previous) ++carry;

    const std::uint64_t high = product_high_high
        + (product_low_high >> 32U)
        + (product_high_low >> 32U)
        + carry;
    return {high, low};
}

struct DecodedBinary64 {
    bool negative{false};
    std::uint64_t significand{0};
    int exponent{0};
};

// Of a finite value.
inline DecodedBinary64 decode_binary64(double value) noexcept {
    const auto bits = portable_bit_cast<std::uint64_t>(value);
    const bool negative = (bits >> 63U) != 0U;
    const std::uint64_t exponent_bits = (bits >> 52U) & 0x7ffU;
    const std::uint64_t fraction =
        bits & ((std::uint64_t{1} << 52U) - 1U);
    if (exponent_bits == 0U) return {negative, fraction, -1074};
    return {
        negative,
        (std::uint64_t{1} << 52U) | fraction,
        static_cast<int>(exponent_bits) - 1075,
    };
}

// Unsigned integers of N 64-bit limbs, least significant first.
template <std::size_t N>
using Limbs = std::array<std::uint64_t, N>;

// value += word * 2^shift for shift < 64 N. The caller chooses N so that the
// sum always fits.
template <std::size_t N>
void add_shifted(
    Limbs<N>& value, std::uint64_t word, std::size_t shift) noexcept {
    std::size_t index = shift / 64U;
    const unsigned offset = static_cast<unsigned>(shift % 64U);
    const std::uint64_t low = word << offset;
    value[index] += low;
    std::uint64_t carry = (offset != 0U ? word >> (64U - offset) : 0U)
        + (value[index] < low ? 1U : 0U);
    while (carry != 0U && ++index < N) {
        value[index] += carry;
        carry = value[index] < carry ? 1U : 0U;
    }
}

template <std::size_t N>
int compare(const Limbs<N>& lhs, const Limbs<N>& rhs) noexcept {
    for (std::size_t index = N; index-- > 0;) {
        if (lhs[index] != rhs[index]) return lhs[index] < rhs[index] ? -1 : 1;
    }
    return 0;
}

// lhs - rhs for lhs >= rhs
template <std::size_t N>
Limbs<N> subtract(const Limbs<N>& lhs, const Limbs<N>& rhs) noexcept {
    Limbs<N> difference{};
    bool borrow = false;
    for (std::size_t index = 0; index < N; ++index) {
        difference[index] = lhs[index] - rhs[index] - (borrow ? 1U : 0U);
        borrow = lhs[index] < rhs[index]
            || (borrow && lhs[index] == rhs[index]);
    }
    return difference;
}

template <std::size_t N>
std::size_t bit_length(const Limbs<N>& value) noexcept {
    for (std::size_t index = N; index-- > 0;) {
        if (value[index] != 0U) {
            return index * 64U
                + static_cast<std::size_t>(std::bit_width(value[index]));
        }
    }
    return 0;
}

// The low 64 bits of value / 2^shift.
template <std::size_t N>
std::uint64_t extract_u64(const Limbs<N>& value, std::size_t shift) noexcept {
    const std::size_t index = shift / 64U;
    const unsigned offset = static_cast<unsigned>(shift % 64U);
    std::uint64_t result = value[index] >> offset;
    if (offset != 0U && index + 1U < N) {
        result |= value[index + 1U] << (64U - offset);
    }
    return result;
}

struct RoundedBinary64 {
    std::uint64_t significand{0};
    int exponent{0};
};

// Round value * 2^unit_exponent once, to nearest with ties to even, to
// significand * 2^exponent with at most 53 bits and an exponent of at least
// -1074. The exponent has no upper limit. unit_exponent is at most -1074.
template <std::size_t N>
RoundedBinary64 round_to_binary64_grid(
    const Limbs<N>& value,
    int unit_exponent) noexcept {
    const std::size_t shift = std::max(
        std::max<std::size_t>(bit_length(value), 53U) - 53U,
        static_cast<std::size_t>(-1074 - unit_exponent));
    std::uint64_t significand = extract_u64(value, shift);
    if (shift != 0U) {
        const std::size_t half_limb = (shift - 1U) / 64U;
        const std::uint64_t half_bit =
            std::uint64_t{1} << ((shift - 1U) % 64U);
        const bool half = (value[half_limb] & half_bit) != 0U;
        bool beyond_half = (value[half_limb] & (half_bit - 1U)) != 0U;
        for (std::size_t index = 0; index < half_limb; ++index) {
            beyond_half = beyond_half || value[index] != 0U;
        }
        if (half && (beyond_half || (significand & 1U) != 0U)) ++significand;
    }
    return {significand, unit_exponent + static_cast<int>(shift)};
}

// A finite binary64 is an integer multiple of 2^-1074. Its square is therefore
// an integer multiple of 2^-2148. The largest finite square reaches bit 4195 in
// those units: |x*y| < 2^2048 becomes an integer < 2^4196. Each side of a
// three-axis across-boundary norm has at most 15 positive / 12 negative
// products. Comparing two distances cross-adds at most 27 products per side,
// hence each integer is < 27*2^4196 < 2^4201. A radius comparison needs at most
// 15 / 13 products. Thus 66*64 = 4224 bits suffice for these expressions, with at
// least 23 spare top bits.
// This is a bound on these callers, not on arbitrary repeated accumulation, and
// nothing checks it at run time.
class ExactBinary64SquareAccumulator {
public:
    static constexpr std::size_t limb_count = 66;
    static_assert(limb_count * 64 >= 4201);

    void add_square(double value) { add_product(value, value); }

    void add_product(double lhs, double rhs) {
        const auto a = decode_binary64(lhs);
        const auto b = decode_binary64(rhs);
        const auto product = exact_norm_multiply_u64(a.significand, b.significand);
        const auto shift = static_cast<std::size_t>(a.exponent + b.exponent + 2148);
        add_shifted(limbs_, product.low, shift);
        add_shifted(limbs_, product.high, shift + 64U);
    }

    void add_accumulator(const ExactBinary64SquareAccumulator& rhs) {
        for (std::size_t index = 0; index < limb_count; ++index) {
            add_shifted(limbs_, rhs.limbs_[index], 64U * index);
        }
    }

    int compare(const ExactBinary64SquareAccumulator& rhs) const noexcept {
        return detail::compare(limbs_, rhs.limbs_);
    }

    // *this must be the larger one.
    ExactBinary64PositiveDyadic positive_difference(
        const ExactBinary64SquareAccumulator& rhs) const {
        // The unit of the limbs is 2^-2148. Rounding in units of 2^-1074 keeps
        // 53 bits of a square below the binary64 range.
        const auto rounded = round_to_binary64_grid(subtract(limbs_, rhs.limbs_), -1074);
        int exponent = 0;
        const double mantissa =
            std::frexp(static_cast<double>(rounded.significand), &exponent);
        return {mantissa, exponent + rounded.exponent - 1074};
    }

private:
    Limbs<limb_count> limbs_{};
};

} // namespace hyowon::core::detail
