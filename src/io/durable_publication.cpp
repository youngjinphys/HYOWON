#include "hyowon/io/durable_publication.hpp"

#include "hyowon/io/close_fd.hpp"

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <system_error>
#include <utility>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/syscall.h>
#elif defined(__APPLE__)
#include <stdio.h>
#endif

namespace hyowon::io {
namespace {

std::runtime_error system_error(const std::string& what) {
    return std::runtime_error(what + ": " + std::strerror(errno));
}

template <typename Call>
int retry_interrupted(Call call) {
    int status = 0;
    do {
        status = call();
    } while (status != 0 && errno == EINTR);
    return status;
}

// Errors by which a kernel or filesystem rejects the request itself.
bool request_unsupported() {
    return errno == ENOSYS || errno == EINVAL || errno == ENOTTY
        || errno == ENOTSUP || errno == EOPNOTSUPP;
}

int rename_without_replacing(const char* from, const char* to) {
#if defined(__linux__) && defined(SYS_renameat2)
    constexpr unsigned rename_noreplace = 1;
    return static_cast<int>(::syscall(
        SYS_renameat2, AT_FDCWD, from, AT_FDCWD, to, rename_noreplace));
#elif defined(__APPLE__)
    return ::renamex_np(from, to, RENAME_EXCL);
#else
    (void)from;
    (void)to;
    errno = ENOSYS;
    return -1;
#endif
}

// Creates an empty object of the kind of `staged` under a name that must be free.
bool claim_name(const char* name, const struct stat& staged, struct stat& claimed) {
    if (S_ISDIR(staged.st_mode)) {
        if (::mkdir(name, S_IRWXU) != 0) return false;
    } else {
        const detail::ScopedFileDescriptor file(::open(
            name, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, S_IRUSR | S_IWUSR));
        if (file.get() < 0) return false;
    }
    return ::lstat(name, &claimed) == 0;
}

void rename_to_free_name(
    const std::filesystem::path& from,
    const std::filesystem::path& to,
    const std::string& role) {
    struct stat staged{};
    if (::lstat(from.c_str(), &staged) != 0) {
        throw system_error("Cannot inspect staged " + role);
    }
    struct stat claimed{};
    bool claims_name = false;
    int status = retry_interrupted(
        [&] { return rename_without_replacing(from.c_str(), to.c_str()); });
    if (status != 0 && request_unsupported()) {
        claims_name = claim_name(to.c_str(), staged, claimed);
        if (claims_name) {
            status = retry_interrupted([&] { return std::rename(from.c_str(), to.c_str()); });
        }
    }
    if (status != 0) {
        const int error = errno;
        struct stat visible{};
        const bool exists = ::lstat(to.c_str(), &visible) == 0;
        // A network filesystem can report an error for a rename that the
        // server has completed; then the name holds the staged object.
        if (!exists || !detail::same_object(visible, staged)) {
            if (claims_name && exists && detail::same_object(visible, claimed)
                && (S_ISDIR(claimed.st_mode) || visible.st_size == 0)) {
                (void)std::remove(to.c_str()); // a directory only while it is empty
            }
            if (error == EEXIST || error == ENOTEMPTY) {
                throw PublicationCollision(
                    role + " destination already exists: " + to.string());
            }
            errno = error;
            throw system_error("Cannot publish " + role + " as " + to.string());
        }
    }
    static std::atomic<bool> reported{false};
    if (claims_name && !reported.exchange(true)) {
        std::fprintf(
            stderr,
            "[publish] NOTE: the filesystem holding %s does not support a no-replace rename; "
            "create-once publication creates the final name empty and renames over it instead.\n",
            to.parent_path().c_str());
    }
}

// Gives precise messages early; the rename itself enforces ExistingOutput::Refuse.
void require_free_or_replaceable(
    const std::filesystem::path& path, const std::string& role, ExistingOutput existing) {
    std::error_code error;
    const auto status = std::filesystem::symlink_status(path, error);
    if (status.type() == std::filesystem::file_type::not_found) return;
    if (error) {
        throw std::runtime_error(
            "Cannot inspect " + role + " destination " + path.string() + ": "
            + error.message());
    }
    if (existing == ExistingOutput::Refuse) {
        throw PublicationCollision(role + " destination already exists: " + path.string());
    }
    if (!std::filesystem::is_regular_file(status)) {
        throw std::runtime_error(
            role + " destination must be absent or a regular non-symlink file: "
            + path.string());
    }
}

void require_nonempty_file(const std::filesystem::path& path, const std::string& role) {
    struct stat status{};
    if (::lstat(path.c_str(), &status) != 0) {
        throw system_error("Cannot inspect staged " + role + " " + path.string());
    }
    if (!S_ISREG(status.st_mode) || status.st_size <= 0) {
        throw std::runtime_error(
            "Staged " + role + " is not a non-empty regular file: " + path.string());
    }
}

// The final path in its resolved parent directory. "new/" and "new/." name the
// directory "new"; `link/..` is resolved as the operating system does.
std::filesystem::path resolve_destination(
    std::filesystem::path path,
    const std::string& role,
    ExistingOutput existing,
    DurablePublication::Kind kind) {
    while (kind == DurablePublication::Kind::Directory
           && (path.filename().empty() || path.filename() == ".")
           && !path.parent_path().empty() && path.parent_path() != path) {
        path = path.parent_path();
    }
    if (path.filename().empty()) {
        throw std::invalid_argument("The path of the " + role + " names no output");
    }
    const auto parent = path.has_parent_path() ? path.parent_path() : ".";
    std::error_code error;
    const auto resolved = std::filesystem::canonical(parent, error);
    if (error || !std::filesystem::is_directory(resolved, error)) {
        throw std::runtime_error(
            role + " parent must be an existing directory: " + parent.string()
            + (error ? " (" + error.message() + ")" : ""));
    }
    path = resolved / path.filename();
    require_free_or_replaceable(path, role, existing);
    return path;
}

} // namespace

StagingDirectory::StagingDirectory(
    const std::filesystem::path& parent, const std::string& role) {
    std::string name = (parent / ".hyowon-stage.XXXXXX").string();
    if (::mkdtemp(name.data()) == nullptr) {
        throw system_error(
            "Cannot create " + role + " staging directory in " + parent.string());
    }
    path_ = std::move(name);
}

void StagingDirectory::remove() noexcept {
    if (path_.empty()) return;
    std::error_code error;
    std::filesystem::remove_all(path_, error);
    if (error) {
        std::fprintf(
            stderr, "[publish] NOTE: cannot remove the staging directory %s: %s\n",
            path_.c_str(), error.message().c_str());
    }
    path_.clear();
}

DurablePublication::DurablePublication(
    const std::filesystem::path& requested_path,
    std::string role,
    ExistingOutput existing,
    Kind kind)
    : role_(std::move(role)),
      existing_(existing),
      kind_(kind),
      final_path_(resolve_destination(requested_path, role_, existing, kind)),
      staging_(final_path_.parent_path(), role_),
      stage_path_(staging_.path() / final_path_.filename()) {
    // With the mode of any new directory: umask and a set-group-ID parent apply.
    if (kind == Kind::Directory) std::filesystem::create_directory(stage_path_);
}

void DurablePublication::publish() {
    require_no_hdf5_close_failures_since(hdf5_close_failure_epoch_, role_);
    if (kind_ == Kind::File) {
        require_nonempty_file(stage_path_, role_);
    } else {
        if (std::filesystem::is_empty(stage_path_)) {
            throw std::runtime_error("The staged " + role_ + " is empty");
        }
        for (const auto& entry : std::filesystem::directory_iterator(stage_path_)) {
            require_nonempty_file(entry.path(), role_ + " entry");
        }
    }
    sync_path(stage_path_);
    require_free_or_replaceable(final_path_, role_, existing_);
    if (existing_ == ExistingOutput::Refuse) {
        rename_to_free_name(stage_path_, final_path_, role_);
    } else if (std::rename(stage_path_.c_str(), final_path_.c_str()) != 0) {
        throw system_error("Cannot replace " + role_ + " " + final_path_.string());
    }
    staging_.remove();
    sync_path(final_path_.parent_path());
}

void publish_text(
    const std::filesystem::path& path,
    std::string_view content,
    const std::string& role,
    ExistingOutput existing) {
    DurablePublication publication(path, role, existing);
    const auto require_success = [&](bool success) {
        if (!success) throw system_error("Failed to write staged " + role + " " + path.string());
    };
    detail::ScopedFileDescriptor file(::open(
        publication.staging_path().c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666));
    require_success(file.get() >= 0);
    while (!content.empty()) {
        const ssize_t written = ::write(file.get(), content.data(), content.size());
        if (written < 0 && errno == EINTR) continue;
        require_success(written > 0);
        content.remove_prefix(static_cast<std::size_t>(written));
    }
    require_success(::close(file.release()) == 0);
    publication.publish();
}

void sync_path(const std::filesystem::path& path) {
    const detail::ScopedFileDescriptor file(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
    if (file.get() < 0) {
        // A process may create and rename entries in a directory that it cannot
        // read (write and search permission only). The new entry exists;
        // flushing it is then left to the filesystem.
        if (errno != EACCES) throw system_error("Cannot open for fsync: " + path.string());
        static std::atomic<bool> reported{false};
        if (!reported.exchange(true)) {
            std::fprintf(
                stderr,
                "[publish] NOTE: %s cannot be opened for reading; a new entry in it "
                "is flushed by the filesystem, not by this process.\n",
                path.c_str());
        }
        return;
    }
#if defined(__APPLE__) && defined(F_FULLFSYNC)
    // On Darwin fsync() only hands the data to the drive; Apple documents
    // F_FULLFSYNC as the request that also flushes the drive's write cache.
    // Some network volumes do not support it.
    if (retry_interrupted([&] { return ::fcntl(file.get(), F_FULLFSYNC); }) == 0) return;
    if (!request_unsupported()) throw system_error("Cannot flush " + path.string());
#endif
    if (retry_interrupted([&] { return ::fsync(file.get()); }) != 0) {
        throw system_error("Cannot fsync " + path.string());
    }
}

void sync_new_directory(const std::filesystem::path& path) {
    const auto directory = std::filesystem::canonical(path);
    sync_path(directory);
    sync_path(directory.parent_path());
}

void create_directories_durable(const std::filesystem::path& path) {
    if (std::filesystem::is_directory(path)) return;
    // Parent first, so that each new entry is flushed after its container.
    if (path.has_relative_path() && path.has_parent_path()) {
        create_directories_durable(path.parent_path());
    }
    if (std::filesystem::create_directory(path)) sync_new_directory(path);
}

void create_directory_exclusive(
    const std::filesystem::path& path, const char* role) {
    std::error_code error;
    if (!std::filesystem::create_directory(path, error)) {
        throw std::runtime_error(
            error ? std::string("Could not create ") + role + ": " + path.string()
                    + " (" + error.message() + ")"
                  : std::string(role) + " already exists: " + path.string());
    }
    sync_new_directory(path);
}

} // namespace hyowon::io
