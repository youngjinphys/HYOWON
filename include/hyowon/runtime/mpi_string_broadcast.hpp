#pragma once

#include <string>
#include <string_view>

namespace hyowon::runtime {

// The text of rank 0 on every rank. All ranks obtain it or throw.
std::string broadcast_string_collective(
    std::string text, int size, const char* context);

// Every rank throws a runtime_error with the text of `requirement` unless all
// of them pass the same bytes.
void require_same_text_on_all_ranks(
    std::string_view value, int size, const char* requirement);

} // namespace hyowon::runtime
