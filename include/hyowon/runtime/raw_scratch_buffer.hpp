#pragma once

#include "hyowon/config/memory_policy.hpp"

#include <cstddef>
#include <string>

namespace hyowon::runtime {

// Untyped scratch bytes in memory or, in disk mode, in an unlinked file. In
// memory mode a transient buffer uses a mapping of its own where
// try_map_transient gives one.
class RawScratchBuffer {
public:
    RawScratchBuffer(
        std::size_t bytes,
        config::ScratchMode mode,
        const std::string& directory,
        const std::string& label,
        bool transient = false);
    ~RawScratchBuffer();

    RawScratchBuffer(const RawScratchBuffer&) = delete;
    RawScratchBuffer& operator=(const RawScratchBuffer&) = delete;
    RawScratchBuffer(RawScratchBuffer&&) = delete;
    RawScratchBuffer& operator=(RawScratchBuffer&&) = delete;

    std::size_t size_bytes() const noexcept { return bytes_; }
    void* data() noexcept { return data_; }

private:
    std::size_t bytes_{0};
    void* data_{nullptr};
    bool mapped_{false};
};

} // namespace hyowon::runtime
