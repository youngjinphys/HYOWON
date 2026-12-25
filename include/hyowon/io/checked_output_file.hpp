#pragma once

#include "hyowon/io/durable_publication.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace hyowon::io {

// A text product of the analyzer, written in a private staging directory beside
// its destination and given its name by publish() once the stream has closed.
// The destination name must be free. Numbers have 17 significant digits. One that
// is not finite, as an overflow leaves it, is refused, and with it the product.
class CheckedOutputFile {
public:
    CheckedOutputFile(
        const std::filesystem::path& path,
        std::string_view role);

    operator std::ofstream&() noexcept { return output_; }

    template <typename Value>
    CheckedOutputFile& operator<<(Value&& value) {
        if constexpr (std::is_floating_point_v<std::remove_cvref_t<Value>>) {
            if (!std::isfinite(value)) refuse_number();
        }
        output_ << std::forward<Value>(value);
        return *this;
    }

    void publish();

private:
    [[noreturn]] void refuse_number() const;

    std::filesystem::path requested_path_;
    std::string role_;
    DurablePublication publication_;
    std::ofstream output_;
};

} // namespace hyowon::io
