// One line of the log on standard error.
#pragma once

#include <iostream>
#include <sstream>

namespace hyowon::runtime {

// Writes the whole line at once: the stream is not buffered, and the pieces of a
// line would mix with the output of other ranks.
template <class... Parts>
void log_line(const Parts&... parts) {
    std::ostringstream line;
    (line << ... << parts) << '\n';
    std::clog << line.str();
}

} // namespace hyowon::runtime
