#include "hyowon/runtime/scratch_file_reservation.hpp"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <unistd.h>

namespace hyowon::runtime {
namespace {

// The configured or platform temporary directory without symbolic links. It is
// created if it is absent.
std::filesystem::path prepare_scratch_directory(const std::string& directory_text) {
    try {
        // No lexical normalisation: `link/..` must refer to the link target's
        // parent, as the operating system resolves it.
        const std::filesystem::path directory = directory_text.empty()
            ? std::filesystem::temp_directory_path()
            : std::filesystem::absolute(directory_text);
        std::filesystem::create_directories(directory);
        return std::filesystem::canonical(directory);
    } catch (const std::filesystem::filesystem_error& error) {
        throw std::runtime_error(
            std::string("Scratch directory is not usable: ") + error.what());
    }
}

// Reserve real backing before publishing a writable mapping so ENOSPC fails here
// rather than on a later mapped write.
void reserve_scratch_file_space(int fd, std::size_t bytes, const std::string& file) {
    const off_t length = static_cast<off_t>(bytes);

#if defined(__APPLE__)
    fstore_t store{};
    store.fst_flags = F_ALLOCATECONTIG;
    store.fst_posmode = F_PEOFPOSMODE;
    store.fst_offset = 0;
    store.fst_length = length;
    if (::fcntl(fd, F_PREALLOCATE, &store) == -1) {
        store.fst_flags = F_ALLOCATEALL;
        if (::fcntl(fd, F_PREALLOCATE, &store) == -1) {
            throw std::runtime_error(
                "Reserving space failed for " + file + ": " + std::strerror(errno));
        }
    }
#else
    int status = 0;
    do {
        status = ::posix_fallocate(fd, 0, length);
    } while (status == EINTR);
    if (status != 0) {
        throw std::runtime_error(
            "Reserving space failed for " + file + ": " + std::strerror(status));
    }
#endif

    // F_PREALLOCATE does not change logical length on macOS. The same-length
    // truncate is harmless after posix_fallocate and keeps this helper exact for
    // every supported POSIX path.
    if (::ftruncate(fd, length) != 0) {
        throw std::runtime_error(
            "ftruncate failed for " + file + ": " + std::strerror(errno));
    }
}

} // namespace

void* map_unlinked_scratch_file(
    const std::string& directory_text,
    const std::string& label,
    std::size_t bytes) {
    const std::filesystem::path directory = prepare_scratch_directory(directory_text);
    const std::string file = "scratch file '" + label + "' of "
        + std::to_string(bytes) + " bytes in '" + directory.string() + "'";
    const std::string pattern =
        (directory / ("hyowon_" + label + "_XXXXXX")).string();
    std::vector<char> writable(pattern.begin(), pattern.end());
    writable.push_back('\0');

    int fd = ::mkstemp(writable.data());
    if (fd < 0) {
        throw std::runtime_error(
            "mkstemp failed for " + file + ": " + std::strerror(errno));
    }
    int unlink_status = 0;
    do {
        unlink_status = ::unlink(writable.data());
    } while (unlink_status != 0 && errno == EINTR);
    if (unlink_status != 0) {
        const int error = errno;
        // Close before formatting an error, which can itself allocate.
        (void)::close(fd);
        throw std::runtime_error(
            "unlink failed for " + file + "; it may remain empty at '"
            + std::string(writable.data()) + "': " + std::strerror(error));
    }

    void* mapping = MAP_FAILED;
    try {
        reserve_scratch_file_space(fd, bytes, file);

        // MAP_SHARED is deliberate: dirty pages remain reclaimable to the
        // backing file. MAP_PRIVATE would turn writes into anonymous
        // copy-on-write pages and contradict the request for disk backing.
        mapping = ::mmap(
            nullptr,
            bytes,
            PROT_READ | PROT_WRITE,
            MAP_SHARED,
            fd,
            0);
        if (mapping == MAP_FAILED) {
            const int error = errno;
            throw std::runtime_error(
                "mmap failed for " + file + ": "
                + std::string(std::strerror(error)));
        }
#if defined(__linux__)
        // Read-ahead does not suit the access pattern. This is only a hint.
        (void)::madvise(mapping, bytes, MADV_RANDOM);
#endif
    } catch (...) {
        (void)::close(fd);
        throw;
    }
    // mmap owns an independent reference to the unlinked backing file.
    // Retaining one descriptor per live buffer is unnecessary and can
    // exhaust RLIMIT_NOFILE while ample mapping/backing capacity remains.
    (void)::close(fd);
    return mapping;
}

} // namespace hyowon::runtime
