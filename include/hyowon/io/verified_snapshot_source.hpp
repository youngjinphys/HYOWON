#pragma once

#include "hyowon/io/hdf5_handle.hpp"

#include <filesystem>
#include <string>

namespace hyowon::io {

// An open snapshot whose bytes are hashed before the first read, and again by
// verify_unchanged() after the last one: what was read in between belongs to
// the recorded SHA-256.
class VerifiedSnapshotSource {
public:
    explicit VerifiedSnapshotSource(
        const std::filesystem::path& path,
        const std::string& expected_sha256 = {});

    hid_t hdf5_file_id() const noexcept { return hdf5_file_.get(); }
    const std::string& sha256() const noexcept { return sha256_; }

    void verify_unchanged() const;

private:
    std::filesystem::path path_;
    std::string sha256_;
    H5FileHandle hdf5_file_;
};

} // namespace hyowon::io
