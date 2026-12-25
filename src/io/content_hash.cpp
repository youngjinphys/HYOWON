#include "hyowon/io/content_hash.hpp"
#include "hyowon/io/close_fd.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace hyowon::io {
namespace {

constexpr std::array<std::uint32_t, 64> kRoundConstants = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
    0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
    0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
    0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
    0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
};

std::uint32_t choose(
    std::uint32_t x, std::uint32_t y, std::uint32_t z) noexcept {
    return (x & y) ^ (~x & z);
}

std::uint32_t majority(
    std::uint32_t x, std::uint32_t y, std::uint32_t z) noexcept {
    return (x & y) ^ (x & z) ^ (y & z);
}

std::uint32_t big_sigma0(std::uint32_t value) noexcept {
    return std::rotr(value, 2) ^ std::rotr(value, 13) ^ std::rotr(value, 22);
}

std::uint32_t big_sigma1(std::uint32_t value) noexcept {
    return std::rotr(value, 6) ^ std::rotr(value, 11) ^ std::rotr(value, 25);
}

std::uint32_t small_sigma0(std::uint32_t value) noexcept {
    return std::rotr(value, 7) ^ std::rotr(value, 18) ^ (value >> 3U);
}

std::uint32_t small_sigma1(std::uint32_t value) noexcept {
    return std::rotr(value, 17) ^ std::rotr(value, 19) ^ (value >> 10U);
}

// Passes the bytes of a regular file to `consume`, piece by piece. `role` begins
// each error text.
template <typename Consume>
void read_pieces(
    const std::filesystem::path& path, const std::string& role, const Consume& consume) {
    const auto failure = [&](const std::string& cause) {
        return std::runtime_error(role + ' ' + path.string() + ' ' + cause);
    };
    // With O_NONBLOCK a FIFO reaches the check without waiting for a writer. For a
    // regular file it changes nothing.
    const detail::ScopedFileDescriptor file(
        ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC));
    struct stat status{};
    if (file.get() < 0 || ::fstat(file.get(), &status) != 0) {
        throw failure(std::string("cannot be opened: ") + std::strerror(errno));
    }
    if (!S_ISREG(status.st_mode)) throw failure("must be a regular file");
    std::array<std::byte, 64U * 1024U> buffer;
    while (true) {
        const ssize_t count = ::read(file.get(), buffer.data(), buffer.size());
        if (count == 0) return;
        if (count < 0) {
            if (errno == EINTR) continue;
            throw failure(std::string("cannot be read: ") + std::strerror(errno));
        }
        consume(std::span<const std::byte>(buffer.data(), static_cast<std::size_t>(count)));
    }
}

} // namespace

void Sha256Accumulator::update(std::span<const std::byte> bytes) {
    total_bytes_ += static_cast<std::uint64_t>(bytes.size());

    const auto* input = reinterpret_cast<const std::uint8_t*>(bytes.data());
    std::size_t remaining = bytes.size();

    // Preserve the block order while avoiding a per-byte copy for complete
    // input blocks. Only the partial leading and trailing blocks are staged.
    if (buffer_size_ != 0 && remaining != 0) {
        const std::size_t copy = std::min(
            buffer_.size() - buffer_size_, remaining);
        std::memcpy(buffer_.data() + buffer_size_, input, copy);
        buffer_size_ += copy;
        input += copy;
        remaining -= copy;
        if (buffer_size_ == buffer_.size()) {
            transform(buffer_.data());
            buffer_size_ = 0;
        }
    }

    while (remaining >= buffer_.size()) {
        transform(input);
        input += buffer_.size();
        remaining -= buffer_.size();
    }

    if (remaining != 0) {
        std::memcpy(buffer_.data(), input, remaining);
        buffer_size_ = remaining;
    }
}

std::string Sha256Accumulator::finish_hex() {
    const std::uint64_t bit_length = total_bytes_ * 8U;

    buffer_[buffer_size_++] = 0x80U;
    if (buffer_size_ > 56U) {
        while (buffer_size_ < buffer_.size()) buffer_[buffer_size_++] = 0U;
        transform(buffer_.data());
        buffer_size_ = 0;
    }
    while (buffer_size_ < 56U) buffer_[buffer_size_++] = 0U;
    for (int shift = 56; shift >= 0; shift -= 8) {
        buffer_[buffer_size_++] = static_cast<std::uint8_t>(
            (bit_length >> static_cast<unsigned int>(shift)) & 0xffU);
    }
    transform(buffer_.data());
    buffer_size_ = 0;

    constexpr char digits[] = "0123456789abcdef";
    std::string digest;
    digest.reserve(SHA256_HEX_CHARACTER_COUNT);
    for (const std::uint32_t word : state_) {
        for (int shift = 28; shift >= 0; shift -= 4) {
            digest.push_back(digits[(word >> static_cast<unsigned int>(shift)) & 0x0fU]);
        }
    }
    return digest;
}

void Sha256Accumulator::transform(const std::uint8_t* block) noexcept {
    std::array<std::uint32_t, 64> schedule{};
    for (std::size_t index = 0; index < 16U; ++index) {
        const std::size_t offset = 4U * index;
        schedule[index] =
            (static_cast<std::uint32_t>(block[offset]) << 24U)
            | (static_cast<std::uint32_t>(block[offset + 1U]) << 16U)
            | (static_cast<std::uint32_t>(block[offset + 2U]) << 8U)
            | static_cast<std::uint32_t>(block[offset + 3U]);
    }
    for (std::size_t index = 16U; index < schedule.size(); ++index) {
        schedule[index] = small_sigma1(schedule[index - 2U])
            + schedule[index - 7U]
            + small_sigma0(schedule[index - 15U])
            + schedule[index - 16U];
    }

    std::uint32_t a = state_[0];
    std::uint32_t b = state_[1];
    std::uint32_t c = state_[2];
    std::uint32_t d = state_[3];
    std::uint32_t e = state_[4];
    std::uint32_t f = state_[5];
    std::uint32_t g = state_[6];
    std::uint32_t h = state_[7];

    for (std::size_t index = 0; index < schedule.size(); ++index) {
        const std::uint32_t temp1 = h + big_sigma1(e) + choose(e, f, g)
            + kRoundConstants[index] + schedule[index];
        const std::uint32_t temp2 = big_sigma0(a) + majority(a, b, c);
        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
}

std::string sha256_bytes(std::span<const std::byte> bytes) {
    Sha256Accumulator hash;
    hash.update(bytes);
    return hash.finish_hex();
}

std::string read_regular_file(
    const std::filesystem::path& path, const std::string& role) {
    constexpr std::size_t maximum_bytes = std::size_t{64} << 20;
    std::string bytes;
    read_pieces(path, role, [&](std::span<const std::byte> piece) {
        bytes.append(reinterpret_cast<const char*>(piece.data()), piece.size());
        if (bytes.size() > maximum_bytes) {
            throw std::runtime_error(role + ' ' + path.string() + " is larger than 64 MiB");
        }
    });
    return bytes;
}

std::string sha256_file(const std::filesystem::path& path, const std::string& role) {
    Sha256Accumulator hash;
    read_pieces(path, role, [&](std::span<const std::byte> piece) { hash.update(piece); });
    return hash.finish_hex();
}

} // namespace hyowon::io
