#pragma once

#include "hyowon/core/types.hpp"

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <optional>
#include <string>
#include <string_view>

#if defined(__APPLE__)
#include <xlocale.h>
#else
#include <locale.h>
#endif

namespace hyowon::math {

namespace detail {

inline bool is_ascii_digit(char c) noexcept { return c >= '0' && c <= '9'; }

// [+-] digits [. digits] [(e|E) [+-] digits], with at least one mantissa digit.
// strtod also accepts hexadecimal floats, "inf", "nan" and leading white space,
// none of which is a decimal literal.
inline bool is_decimal_literal(std::string_view text) noexcept {
    std::size_t i = 0;
    const std::size_t n = text.size();
    if (i < n && (text[i] == '+' || text[i] == '-')) ++i;
    std::size_t digits = 0;
    while (i < n && is_ascii_digit(text[i])) { ++i; ++digits; }
    if (i < n && text[i] == '.') {
        ++i;
        while (i < n && is_ascii_digit(text[i])) { ++i; ++digits; }
    }
    if (digits == 0) return false;
    if (i < n && (text[i] == 'e' || text[i] == 'E')) {
        ++i;
        if (i < n && (text[i] == '+' || text[i] == '-')) ++i;
        std::size_t exponent_digits = 0;
        while (i < n && is_ascii_digit(text[i])) { ++i; ++exponent_digits; }
        if (exponent_digits == 0) return false;
    }
    return i == n;
}

} // namespace detail

// The binary64 value nearest to a decimal number, whatever the numeric locale of
// the process is; empty for any other text and for a number that is too large.
// Apple's libc++ before LLVM 20 has no floating std::from_chars.
inline std::optional<core::Real> decimal_real(std::string_view text) {
    if (!detail::is_decimal_literal(text)) return std::nullopt;
    const std::string buffer(text);
    const locale_t c_locale = newlocale(LC_NUMERIC_MASK, "C", static_cast<locale_t>(0));
    if (c_locale == static_cast<locale_t>(0)) throw std::bad_alloc();
    const core::Real value = strtod_l(buffer.c_str(), nullptr, c_locale);
    freelocale(c_locale);
    if (!std::isfinite(value)) return std::nullopt;
    return value;
}

} // namespace hyowon::math
