// What the TreePM short-range force uses of a tree node that the opening
// criterion accepts. Monopole takes the node's total mass at its center of
// mass. SecondMoment, the value an absent gravity.tree_multipole resolves to,
// adds the force term from an approximate second moment about that center.
#pragma once

#include <array>
#include <optional>
#include <string_view>

namespace hyowon::gravity {

enum class TreeMultipole : unsigned char { Monopole, SecondMoment };

inline constexpr std::string_view TREE_MULTIPOLE_MONOPOLE_NAME = "monopole";
inline constexpr std::string_view TREE_MULTIPOLE_SECOND_MOMENT_NAME = "second_moment";
// For messages that list the accepted values.
inline constexpr std::string_view TREE_MULTIPOLE_NAMES = "monopole, second_moment";

inline constexpr std::string_view tree_multipole_name(TreeMultipole multipole) noexcept {
    switch (multipole) {
        case TreeMultipole::Monopole: return TREE_MULTIPOLE_MONOPOLE_NAME;
        case TreeMultipole::SecondMoment: return TREE_MULTIPOLE_SECOND_MOMENT_NAME;
    }
    return "unknown";
}

inline constexpr std::optional<TreeMultipole> parse_tree_multipole(
    std::string_view name) noexcept {
    if (name == TREE_MULTIPOLE_MONOPOLE_NAME) return TreeMultipole::Monopole;
    if (name == TREE_MULTIPOLE_SECOND_MOMENT_NAME) return TreeMultipole::SecondMoment;
    return std::nullopt;
}

// Approximation to sum_a m_a d_a d_a^T for sources at d_a from the node's
// center of mass, normalized by node mass * side_length^2: xx, yy, zz, xy, xz, yz.
using NodeSecondMoment = std::array<float, 6>;

} // namespace hyowon::gravity
