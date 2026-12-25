#include "hyowon/io/verified_snapshot_source.hpp"

#include "hyowon/io/content_hash.hpp"

#include <stdexcept>

namespace hyowon::io {

VerifiedSnapshotSource::VerifiedSnapshotSource(
    const std::filesystem::path& path,
    const std::string& expected_sha256)
    : path_(path), sha256_(sha256_file(path, "Snapshot")) {
    if (!expected_sha256.empty() && sha256_ != expected_sha256) {
        throw std::runtime_error(
            "Snapshot disagrees with the expected SHA-256: expected="
            + expected_sha256 + ", observed=" + sha256_);
    }
    hdf5_file_ = H5FileHandle::checked(
        H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT),
        "open snapshot '" + path.string() + "' as an HDF5 file");
}

void VerifiedSnapshotSource::verify_unchanged() const {
    const std::string observed = sha256_file(path_, "Snapshot");
    if (observed != sha256_) {
        throw std::runtime_error(
            "Snapshot file changed while it was read: expected sha256="
            + sha256_ + ", observed=" + observed);
    }
}

} // namespace hyowon::io
