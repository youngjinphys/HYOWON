#pragma once

#include <cstddef>

namespace hyowon::io {

// The longest provenance text that is written or read. The texts list the paths,
// the label and the snapshot targets of a run, a target in at most 46 bytes.
inline constexpr std::size_t MAXIMUM_PERSISTED_PROVENANCE_TEXT_BYTES =
    64U * 1024U * 1024U;

} // namespace hyowon::io
