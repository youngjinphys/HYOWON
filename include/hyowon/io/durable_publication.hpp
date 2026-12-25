#pragma once

#include "hyowon/io/hdf5_handle.hpp"

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>

namespace hyowon::io {

enum class ExistingOutput { Replace, Refuse };

// The final name was taken, as opposed to an error of the storage.
class PublicationCollision : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// A private (0700) directory in `parent`, so that no other user can place an
// object at a path inside it. It is removed with its content in the end.
class StagingDirectory {
public:
    StagingDirectory(const std::filesystem::path& parent, const std::string& role);
    ~StagingDirectory() { remove(); }
    StagingDirectory(const StagingDirectory&) = delete;
    StagingDirectory& operator=(const StagingDirectory&) = delete;

    const std::filesystem::path& path() const noexcept { return path_; }
    // A failure is reported on stderr and is not an error of the caller.
    void remove() noexcept;

private:
    std::filesystem::path path_;
};

// One output that is written beside its final name and gets that name when it is
// complete. The caller writes the file, or the files of the directory, at
// staging_path(); without publish() nothing of it remains.
class DurablePublication {
public:
    enum class Kind { File, Directory };

    DurablePublication(
        const std::filesystem::path& requested_path,
        std::string role,
        ExistingOutput existing = ExistingOutput::Refuse,
        Kind kind = Kind::File);

    const std::filesystem::path& staging_path() const noexcept { return stage_path_; }

    // Refuses an empty file, an empty directory, one that holds anything but
    // non-empty regular files, and any failed HDF5 close since construction.
    // The files of a directory must have been synced by their writers.
    //
    // Where the filesystem refuses a no-replace rename (NFS, Lustre), an
    // exclusive create takes the final name with an empty object of the same
    // kind and rename() replaces that object. Readers can see the empty object
    // for that moment, and a process killed in between leaves it: a later run
    // refuses the name as existing.
    //
    // The parent directory is flushed after the rename, so an error can be thrown
    // when the output is already visible.
    void publish();

private:
    std::string role_;
    ExistingOutput existing_;
    Kind kind_;
    std::uint64_t hdf5_close_failure_epoch_{current_hdf5_close_failure_epoch()};
    std::filesystem::path final_path_;
    StagingDirectory staging_;
    std::filesystem::path stage_path_;
};

void publish_text(
    const std::filesystem::path& path,
    std::string_view content,
    const std::string& role,
    ExistingOutput existing = ExistingOutput::Refuse);

// Flushes a file, or the entries of a directory, to the storage. An object that
// this process may not read cannot be flushed; that is reported once.
void sync_path(const std::filesystem::path& path);

// Flushes a new directory and its entry in the parent directory.
void sync_new_directory(const std::filesystem::path& path);

// Create a directory tree and flush every new entry.
void create_directories_durable(const std::filesystem::path& path);

// Creates and flushes one directory whose name must be free.
void create_directory_exclusive(const std::filesystem::path& path, const char* role);

} // namespace hyowon::io
