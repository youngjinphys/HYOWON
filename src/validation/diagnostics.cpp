#include "hyowon/validation/diagnostics.hpp"
#include "hyowon/io/json_escape.hpp"

#include <locale>
#include <sstream>
#include <utility>

namespace hyowon {
namespace validation {

DiagnosticReport::DiagnosticReport(io::RunMetadata metadata)
    : metadata_(std::move(metadata)) {}

void DiagnosticReport::add_check(DiagnosticCheck check) {
    checks_.push_back(std::move(check));
}

std::string DiagnosticReport::to_json() const {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.precision(17);
    out << "{\"product_kind\":\"diagnostic_report\""
        << ",\"metadata\":" << metadata_.to_json()
        << ",\"checks\":[";
    for (std::size_t i = 0; i < checks_.size(); ++i) {
        const auto& check = checks_[i];
        if (i != 0) out << ",";
        out << "{";
        out << "\"name\":\"" << io::json_escape(check.name) << "\",";
        out << "\"value\":" << io::JsonReal{check.value};
        out << ",\"units\":\"" << io::json_escape(check.units) << "\",";
        out << "\"message\":\"" << io::json_escape(check.message) << "\"";
        out << "}";
    }
    out << "]}";
    return out.str();
}

} // namespace validation
} // namespace hyowon
