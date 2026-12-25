#pragma once

#include "hyowon/config/memory_policy.hpp"
#include "hyowon/core/types.hpp"
#include "hyowon/runtime/raw_scratch_buffer.hpp"

#include <cstddef>
#include <string>

namespace hyowon {
namespace runtime {

// Uninitialized core::Real scratch with the arguments of RawScratchBuffer;
// transient in memory mode.
class RealScratchBuffer {
public:
    RealScratchBuffer(
        std::size_t elements,
        config::ScratchMode mode,
        const std::string& directory,
        const std::string& label)
        : storage_(elements * sizeof(core::Real), mode, directory, label, true) {}

    std::size_t size() const noexcept { return storage_.size_bytes() / sizeof(core::Real); }
    core::Real* data() noexcept { return static_cast<core::Real*>(storage_.data()); }
    core::Real& operator[](std::size_t index) { return data()[index]; }

private:
    RawScratchBuffer storage_;
};

} // namespace runtime
} // namespace hyowon
