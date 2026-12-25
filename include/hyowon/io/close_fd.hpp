#pragma once

#include <utility>

#include <sys/stat.h>
#include <unistd.h>

namespace hyowon::io::detail {

// Closes a descriptor once. An interrupted close() is not repeated: the
// descriptor is released all the same, and its number can already belong to
// another file.
class ScopedFileDescriptor {
public:
    explicit ScopedFileDescriptor(int descriptor) noexcept
        : descriptor_(descriptor) {}
    ~ScopedFileDescriptor() {
        if (descriptor_ >= 0) (void)::close(descriptor_);
    }
    ScopedFileDescriptor(const ScopedFileDescriptor&) = delete;
    ScopedFileDescriptor& operator=(const ScopedFileDescriptor&) = delete;

    int get() const noexcept { return descriptor_; }
    int release() noexcept { return std::exchange(descriptor_, -1); }

private:
    int descriptor_;
};

// The same file system object, whatever its content is now.
inline bool same_object(const struct stat& lhs, const struct stat& rhs) noexcept {
    return lhs.st_dev == rhs.st_dev && lhs.st_ino == rhs.st_ino
        && (lhs.st_mode & S_IFMT) == (rhs.st_mode & S_IFMT);
}

} // namespace hyowon::io::detail
