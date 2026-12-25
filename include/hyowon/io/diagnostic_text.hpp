#pragma once

#include <string>
#include <string_view>

namespace hyowon::io {

// Quote an untrusted byte string for a human-readable diagnostic. Printable
// ASCII remains readable; every terminal control and non-ASCII byte is made
// inert with a fixed-width hexadecimal escape.
inline std::string quote_diagnostic_value(std::string_view value) {
    static constexpr char hexadecimal[] = "0123456789abcdef";

    std::string quoted;
    quoted.push_back('"');
    for (const unsigned char byte : value) {
        if (byte >= 0x20U && byte <= 0x7eU) {
            if (byte == static_cast<unsigned char>('"')
                || byte == static_cast<unsigned char>('\\')) {
                quoted.push_back('\\');
            }
            quoted.push_back(static_cast<char>(byte));
            continue;
        }
        quoted.push_back('\\');
        quoted.push_back('x');
        quoted.push_back(hexadecimal[(byte >> 4U) & 0x0fU]);
        quoted.push_back(hexadecimal[byte & 0x0fU]);
    }
    quoted.push_back('"');
    return quoted;
}

} // namespace hyowon::io
