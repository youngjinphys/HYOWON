#include "hyowon/runtime/raw_scratch_buffer.hpp"

#include "hyowon/core/transient_mapping.hpp"
#include "hyowon/runtime/scratch_file_reservation.hpp"

#include <cstdlib>
#include <new>

#include <sys/mman.h>

namespace hyowon::runtime {

RawScratchBuffer::RawScratchBuffer(
    std::size_t bytes,
    config::ScratchMode mode,
    const std::string& directory,
    const std::string& label,
    bool transient)
    : bytes_(bytes) {
    if (bytes_ == 0) return;

    if (config::uses_file_backed_scratch(mode)) {
        data_ = map_unlinked_scratch_file(directory, label, bytes_);
        mapped_ = true;
        return;
    }

    if (transient) {
        data_ = core::detail::try_map_transient(bytes_);
        mapped_ = data_ != nullptr;
    }
    if (!data_) data_ = std::malloc(bytes_);
    if (!data_) throw std::bad_alloc();
}

RawScratchBuffer::~RawScratchBuffer() {
    if (mapped_) {
        (void)::munmap(data_, bytes_);
        return;
    }
    std::free(data_);
}

} // namespace hyowon::runtime
