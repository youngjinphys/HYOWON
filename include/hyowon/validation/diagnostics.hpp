#pragma once

#include "hyowon/io/metadata.hpp"
#include "hyowon/core/types.hpp"
#include <string>
#include <vector>

namespace hyowon {
namespace validation {

struct DiagnosticCheck {
    std::string name;
    core::Real value{0.0};
    std::string units;
    std::string message;
};

class DiagnosticReport {
public:
    explicit DiagnosticReport(io::RunMetadata metadata);

    void add_check(DiagnosticCheck check);

    std::string to_json() const;

private:
    io::RunMetadata metadata_;
    std::vector<DiagnosticCheck> checks_;
};

} // namespace validation
} // namespace hyowon
