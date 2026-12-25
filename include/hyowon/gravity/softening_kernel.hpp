// The softened pair force that the TreePM short-range leg completes.
//
// Plummer: force G m r / (r^2 + eps^2)^(3/2), different from Newtonian at every
// radius. Records without a softening kernel mean this one.
//
// WendlandC2 is the default softening of SWIFT (src/kernel_gravity.h, as of
// v2026.04): the potential of the Wendland C2 density
//   rho(r) = 21 m / (2 pi H^3) (1 - u)^4 (1 + 4 u),  u = r / H < 1,
// with support H = 3 eps, so that the potential at r = 0 is -G m / eps as for
// Plummer (eps is the Plummer-equivalent length). The force is exactly
// Newtonian from r = H on. With u < 1 the force is G m w(u) / r^2 and the
// potential G m W(u) / H, with
//   w(u) = 14 u^3 - 84 u^5 + 140 u^6 - 90 u^7 + 21 u^8,
//   W(u) = 3 u^7 - 15 u^6 + 28 u^5 - 21 u^4 + 7 u^2 - 3.
//
// CubicSpline is the softening of Gadget-2 (Springel 2005, MNRAS 364, 1105),
// which SWIFT uses when built with GADGET2_SOFTENING_CORRECTION: the potential
// of the cubic spline density
//   rho(r) = 8 m / (pi H^3) (1 - 6 u^2 + 6 u^3),  u < 1/2,
//   rho(r) = 8 m / (pi H^3) 2 (1 - u)^3,           1/2 <= u < 1,
// with support H = 2.8 eps, so that the potential at r = 0 is again -G m / eps.
// With w(u) and W(u) defined as above,
//   w(u) = 32/3 u^3 - 192/5 u^5 + 32 u^6,                        u < 1/2,
//   w(u) = 64/3 u^3 - 48 u^4 + 192/5 u^5 - 32/3 u^6 - 1/15,      1/2 <= u < 1,
//   W(u) = -14/5 + 16/3 u^2 - 48/5 u^4 + 32/5 u^5,               u < 1/2,
//   W(u) = -16/5 + 1/(15 u) + 32/3 u^2 - 16 u^3 + 48/5 u^4 - 32/15 u^5.
#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace hyowon::gravity {

enum class SofteningKernel : unsigned char { Plummer, WendlandC2, CubicSpline };

inline constexpr std::string_view SOFTENING_KERNEL_PLUMMER_NAME = "plummer";
inline constexpr std::string_view SOFTENING_KERNEL_WENDLAND_C2_NAME = "wendland_c2";
inline constexpr std::string_view SOFTENING_KERNEL_CUBIC_SPLINE_NAME = "cubic_spline";
// For messages that list the accepted values.
inline constexpr std::string_view SOFTENING_KERNEL_NAMES =
    "plummer, wendland_c2, cubic_spline";

inline constexpr std::string_view softening_kernel_name(
    SofteningKernel kernel) noexcept {
    switch (kernel) {
        case SofteningKernel::Plummer: return SOFTENING_KERNEL_PLUMMER_NAME;
        case SofteningKernel::WendlandC2: return SOFTENING_KERNEL_WENDLAND_C2_NAME;
        case SofteningKernel::CubicSpline: return SOFTENING_KERNEL_CUBIC_SPLINE_NAME;
    }
    return "unknown";
}

inline constexpr std::optional<SofteningKernel> parse_softening_kernel(
    std::string_view name) noexcept {
    if (name == SOFTENING_KERNEL_PLUMMER_NAME) return SofteningKernel::Plummer;
    if (name == SOFTENING_KERNEL_WENDLAND_C2_NAME) return SofteningKernel::WendlandC2;
    if (name == SOFTENING_KERNEL_CUBIC_SPLINE_NAME) return SofteningKernel::CubicSpline;
    return std::nullopt;
}

// The run metadata's treepm_short_range_composition: the kernel's name and
// this suffix, Plummer included.
inline constexpr std::string_view SOFTENING_KERNEL_COMPOSITION_SUFFIX =
    "_total_minus_newtonian_long";

inline std::string softening_kernel_composition(SofteningKernel kernel) {
    return std::string(softening_kernel_name(kernel))
        + std::string(SOFTENING_KERNEL_COMPOSITION_SUFFIX);
}

inline constexpr std::optional<SofteningKernel> parse_softening_kernel_composition(
    std::string_view composition) noexcept {
    if (!composition.ends_with(SOFTENING_KERNEL_COMPOSITION_SUFFIX)) return std::nullopt;
    composition.remove_suffix(SOFTENING_KERNEL_COMPOSITION_SUFFIX.size());
    return parse_softening_kernel(composition);
}

// Supports H of the compact kernels in units of eps. The configuration and the
// pair potential form H as a long double product; the binary64 tree force rounds
// the factor and H to binary64. That does not matter at H, where the force
// difference vanishes with at least the fourth power of 1 - r/H.
inline constexpr long double WENDLAND_C2_SUPPORT_OVER_EPS = 3.0L;
// 2.8 is not a binary fraction: this is its nearest long double.
inline constexpr long double CUBIC_SPLINE_SUPPORT_OVER_EPS = 2.8L;

// The support in units of eps of a compact kernel; Plummer has none.
inline constexpr std::optional<long double> softening_kernel_support_over_eps(
    SofteningKernel kernel) noexcept {
    switch (kernel) {
        case SofteningKernel::WendlandC2: return WENDLAND_C2_SUPPORT_OVER_EPS;
        case SofteningKernel::CubicSpline: return CUBIC_SPLINE_SUPPORT_OVER_EPS;
        case SofteningKernel::Plummer: break;
    }
    return std::nullopt;
}

} // namespace hyowon::gravity
