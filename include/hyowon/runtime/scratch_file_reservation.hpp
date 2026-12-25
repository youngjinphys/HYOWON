#pragma once

#include <cstddef>
#include <string>

namespace hyowon::runtime {

// Map `bytes` (nonzero) of a new scratch file for reading and writing. The file
// is created in `directory`, or in the platform temporary directory if that is
// empty, is named after `label` and is unlinked at once, so that the mapping is
// its only reference. The caller releases it with munmap. POSIX platforms only.
void* map_unlinked_scratch_file(
    const std::string& directory,
    const std::string& label,
    std::size_t bytes);

} // namespace hyowon::runtime
