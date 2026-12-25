// Shared RFC 8259 JSON helpers for strings and real numbers.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>

namespace hyowon::io {

// Bytes in the UTF-8 sequence that starts `text`, or 0 if it is ill-formed:
// a stray or missing continuation byte, an overlong form, a surrogate or a
// value above U+10FFFF (Unicode Standard, table 3-7).
constexpr std::size_t utf8_sequence_length(std::string_view text) noexcept {
    const auto within = [&](std::size_t index, unsigned int low, unsigned int high) {
        if (index >= text.size()) return false;
        const unsigned int byte = static_cast<unsigned char>(text[index]);
        return byte >= low && byte <= high;
    };
    if (within(0, 0x00U, 0x7fU)) return 1;
    if (within(0, 0xc2U, 0xdfU)) return within(1, 0x80U, 0xbfU) ? 2 : 0;
    if (within(0, 0xe0U, 0xefU)) {
        const unsigned int low = within(0, 0xe0U, 0xe0U) ? 0xa0U : 0x80U;
        const unsigned int high = within(0, 0xedU, 0xedU) ? 0x9fU : 0xbfU;
        return within(1, low, high) && within(2, 0x80U, 0xbfU) ? 3 : 0;
    }
    if (within(0, 0xf0U, 0xf4U)) {
        const unsigned int low = within(0, 0xf0U, 0xf0U) ? 0x90U : 0x80U;
        const unsigned int high = within(0, 0xf4U, 0xf4U) ? 0x8fU : 0xbfU;
        return within(1, low, high) && within(2, 0x80U, 0xbfU)
            && within(3, 0x80U, 0xbfU) ? 4 : 0;
    }
    return 0;
}

// Well-formed UTF-8 is copied unchanged. A path may hold any byte, so each
// byte outside a well-formed sequence is written as \ufffd.
inline void append_json_escaped(std::ostream& out, std::string_view value) {
    static constexpr char hex[] = "0123456789abcdef";
    while (!value.empty()) {
        const std::size_t length = utf8_sequence_length(value);
        if (length == 0) {
            out << "\\ufffd";
            value.remove_prefix(1);
            continue;
        }
        if (length > 1) {
            out.write(value.data(), static_cast<std::streamsize>(length));
            value.remove_prefix(length);
            continue;
        }
        const unsigned char ch = static_cast<unsigned char>(value.front());
        value.remove_prefix(1);
        switch (ch) {
            case '"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\b': out << "\\b"; break;
            case '\f': out << "\\f"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (ch < 0x20U) {
                    const std::array<char, 6> escape{
                        '\\', 'u', '0', '0',
                        hex[(ch >> 4U) & 0x0fU],
                        hex[ch & 0x0fU]};
                    out.write(escape.data(), static_cast<std::streamsize>(escape.size()));
                } else {
                    out.put(static_cast<char>(ch));
                }
                break;
        }
    }
}

inline std::string json_escape(std::string_view value) {
    std::ostringstream out;
    // A stream that cannot grow must throw, not return truncated text.
    out.exceptions(std::ios::badbit | std::ios::failbit);
    append_json_escaped(out, value);
    return out.str();
}

// A real number in the format of the stream. JSON has no infinity and no NaN:
// both are written as null.
struct JsonReal {
    double value;
};

inline std::ostream& operator<<(std::ostream& out, JsonReal number) {
    return std::isfinite(number.value) ? out << number.value : out << "null";
}

} // namespace hyowon::io
