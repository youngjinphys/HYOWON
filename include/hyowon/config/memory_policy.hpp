#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace hyowon {
namespace config {

enum class ScratchMode {
    Memory,
    Disk
};

std::string_view scratch_mode_name(ScratchMode mode) noexcept;
std::optional<ScratchMode> parse_scratch_mode(std::string value);

constexpr bool uses_file_backed_scratch(ScratchMode mode) noexcept {
    return mode == ScratchMode::Disk;
}

// Where scratch arrays are placed.
struct MemoryPolicyParams {
    // IC planner and LPT work arrays.
    ScratchMode ic_scratch_mode{ScratchMode::Memory};
    // PM meshes and CIC assignment during evolution. Does not change the numerical
    // method.
    ScratchMode evolution_scratch_mode{ScratchMode::Memory};
    std::string scratch_directory{""};
    bool low_memory_checkpoints{false};
};

} // namespace config
} // namespace hyowon
