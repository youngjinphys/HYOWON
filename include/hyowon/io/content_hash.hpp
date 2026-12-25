#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

namespace hyowon::io {

inline constexpr std::size_t SHA256_HEX_CHARACTER_COUNT = 64U;

// Incremental SHA-256 equivalent to hashing concatenated update() inputs.
class Sha256Accumulator {
public:
    void update(std::span<const std::byte> bytes);

    std::string finish_hex();

private:
    void transform(const std::uint8_t* block) noexcept;

    std::array<std::uint32_t, 8> state_ = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U,
    };
    std::array<std::uint8_t, 64> buffer_{};
    std::size_t buffer_size_{0};
    std::uint64_t total_bytes_{0};
};

// Canonical digest text: exactly 64 lowercase hexadecimal characters.
inline bool is_canonical_sha256(std::string_view value) noexcept {
    if (value.size() != SHA256_HEX_CHARACTER_COUNT) return false;
    for (const char character : value) {
        const bool decimal = character >= '0' && character <= '9';
        const bool lower_hex = character >= 'a' && character <= 'f';
        if (!decimal && !lower_hex) return false;
    }
    return true;
}

std::string sha256_bytes(std::span<const std::byte> bytes);

// Hash exactly the string_view bytes; no terminator or metadata is added.
inline std::string sha256_text(std::string_view text) {
    return sha256_bytes(std::as_bytes(std::span{text.data(), text.size()}));
}

// The bytes of a regular file of at most 64 MiB. `role` begins each error text.
std::string read_regular_file(
    const std::filesystem::path& path, const std::string& role);

// The SHA-256 of a regular file.
std::string sha256_file(const std::filesystem::path& path, const std::string& role);

} // namespace hyowon::io
