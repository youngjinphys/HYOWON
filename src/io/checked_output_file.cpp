#include "hyowon/io/checked_output_file.hpp"

#include <stdexcept>
#include <string>
#include <locale>

namespace hyowon::io {
namespace {

std::runtime_error output_error(
    std::string_view operation,
    const std::filesystem::path& path,
    std::string_view role) {
    return std::runtime_error(
        "Failed while " + std::string(operation) + " " + std::string(role)
        + ": " + path.string());
}

} // namespace

CheckedOutputFile::CheckedOutputFile(
    const std::filesystem::path& path,
    std::string_view role)
    : requested_path_(path),
      role_(role),
      publication_(
          path,
          std::string(role)),
      output_(
          publication_.staging_path(),
          std::ios::binary | std::ios::trunc) {
    if (!output_) {
        throw output_error("creating staged", path, role);
    }
    output_.imbue(std::locale::classic());
    output_.precision(17);
}

void CheckedOutputFile::refuse_number() const {
    throw std::overflow_error(
        "A number for " + requested_path_.filename().string() + " is not finite");
}

void CheckedOutputFile::publish() {
    output_.close();
    if (!output_) {
        throw output_error("writing staged", requested_path_, role_);
    }
    publication_.publish();
}

} // namespace hyowon::io
