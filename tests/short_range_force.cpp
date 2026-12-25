// The TreePM short-range pair force and potential of every softening kernel.
//
// 1. Tables: the polynomial of each interval against g and M in long double,
//    within the error bound of the tables.
// 2. Random pairs up to q = r / r_s = 20, inside and outside the supports of the
//    compact kernels, against the closed forms of softening_kernel.hpp in long
//    double: the force within 24 rounding errors of the two forces whose
//    difference it is, twice the largest seen, and the potential within 4 of the
//    softened potential.
// 3. Values from mpmath, computed from the closed forms with 25 digits.
// 4. The potential differentiates to the force, also beside the joints of the
//    kernels; a central difference with step r 2^-17 is good to 1e-10.
// 5. a(-d) = -a(d) bit for bit, and a zero component of d gives +0.
#include "hyowon/core/portable_bit_cast.hpp"
#include "hyowon/core/types.hpp"
#include "hyowon/cosmology/units.hpp"
#include "hyowon/gravity/force_split.hpp"
#include "hyowon/gravity/softening_kernel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <string>

namespace {

using namespace hyowon;
using gravity::ForceSplitKernel;
using gravity::SofteningKernel;
namespace detail = gravity::detail;

constexpr long double u = 0x1p-53L;
constexpr long double G = cosmology::units::G;
constexpr long double inv_sqrt_pi = 0.564189583547756286948079451560772586L;
// The closed forms need extra digits. Where long double has none, they are good
// to about 1e-12 of the larger term.
constexpr bool wide = std::numeric_limits<long double>::digits >= 64;
constexpr std::array kernels{
    SofteningKernel::Plummer, SofteningKernel::WendlandC2, SofteningKernel::CubicSpline};

int failures = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    if (++failures <= 20) std::cerr << "short_range_force: " << what << '\n';
}

long double multiplier(long double q) {
    return std::erfc(q / 2) + q * inv_sqrt_pi * std::exp(-q * q / 4);
}

// g(q) = (1 - M) / q^3 by its alternating series, for q <= 2.
long double g_series(long double q) {
    long double total = 0.0L;
    long double term = inv_sqrt_pi;
    for (int k = 0; k < 40; ++k) {
        total += term / (2 * (2 * k + 3));
        term *= -q * q / 4 / (k + 1);
    }
    return total;
}

void check_tables() {
    for (int j = 0; j < detail::short_force_interval_count; ++j) {
        const double low = static_cast<double>(j) / detail::short_force_intervals_per_unit;
        const double high = static_cast<double>(j + 1) / detail::short_force_intervals_per_unit;
        const bool is_g = j < detail::short_force_split_interval;
        // The largest bounds of the two functions in short_force_tables.inc.
        const long double bound = (is_g ? 1.854L : 3.113L) * u;
        for (int i = 0; i <= 64; ++i) {
            const double q = i == 64 ? std::nextafter(high, 0.0) : low + (high - low) * i / 64;
            const auto table = detail::short_force_table_value(q);
            const long double exact = is_g ? g_series(q) : multiplier(q);
            check(table.interval == j && std::abs(table.value - exact) <= (bound + 0.01L * u) * exact,
                  "table interval " + std::to_string(j) + " at q = " + std::to_string(q));
        }
    }
}

long double support_of(SofteningKernel kernel, long double eps) {
    return gravity::softening_kernel_support_over_eps(kernel).value_or(0.0L) * eps;
}

// What the pair functions compute, per G m d or -G m, and the size of the terms
// that they subtract.
struct Exact {
    long double force, force_size;
    long double potential, potential_size;
};

Exact closed_forms(SofteningKernel kernel, long double r, long double eps, long double rs) {
    const long double q = r / rs, r3 = r * r * r;
    const long double m = multiplier(q);
    const long double smooth = q < 2 ? g_series(q) * q * q * q : 1 - m;  // 1 - M
    long double w = 1, missing = 0, soft = 1 / r;  // enclosed mass, 1 - w, potential
    const long double h = support_of(kernel, eps), x = h > 0 ? r / h : 1;
    if (kernel == SofteningKernel::Plummer) {
        const long double ratio = eps / r;
        missing = -std::expm1(-1.5L * std::log1p(ratio * ratio));
        w = std::pow(r / std::hypot(r, eps), 3);
        soft = 1 / std::hypot(r, eps);
    } else if (x < 1 && kernel == SofteningKernel::WendlandC2) {
        w = 14 * std::pow(x, 3) - 84 * std::pow(x, 5) + 140 * std::pow(x, 6)
            - 90 * std::pow(x, 7) + 21 * std::pow(x, 8);
        soft = -(3 * std::pow(x, 7) - 15 * std::pow(x, 6) + 28 * std::pow(x, 5)
                 - 21 * std::pow(x, 4) + 7 * x * x - 3) / h;
    } else if (x < 0.5L) {
        w = 32 / 3.0L * std::pow(x, 3) - 38.4L * std::pow(x, 5) + 32 * std::pow(x, 6);
        soft = -(-2.8L + 16 / 3.0L * x * x - 9.6L * std::pow(x, 4) + 6.4L * std::pow(x, 5)) / h;
    } else if (x < 1) {
        w = 64 / 3.0L * std::pow(x, 3) - 48 * std::pow(x, 4) + 38.4L * std::pow(x, 5)
            - 32 / 3.0L * std::pow(x, 6) - 1 / 15.0L;
        soft = -(-3.2L + 1 / (15 * x) + 32 / 3.0L * x * x - 16 * std::pow(x, 3)
                 + 9.6L * std::pow(x, 4) - 32 / 15.0L * std::pow(x, 5)) / h;
    }
    Exact exact;
    // The two ways of the code to form w - (1 - M). A rounding error of q counts
    // up to q^2 / 2 times in M.
    const bool direct = q < 2 || (kernel != SofteningKernel::Plummer && x < 1);
    exact.force = (direct ? w - smooth : m - missing) / r3;
    exact.force_size = (direct ? w + smooth : m * (1 + q * q / 12) + missing) / r3;
    exact.potential = soft - std::erf(q / 2) / r;
    exact.potential_size = soft;
    return exact;
}

void check_random_pairs() {
    std::mt19937_64 random(20261225);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::normal_distribution<double> normal;
    const long double tolerance = wide ? 24 * u : 1e-12L;
    std::array<long double, 2> worst{};
    for (int i = 0; i < 120000; ++i) {
        const auto kernel = kernels[static_cast<std::size_t>(i) % 3];
        const double rs = std::exp2(-10.0 + 12.0 * unit(random));
        const double eps = rs * std::exp2(-13.0 + 14.0 * unit(random));
        const double support = std::max(eps, static_cast<double>(support_of(kernel, eps)));
        double length = i % 2 == 0 ? 1.2 * support * unit(random)
                                   : rs * (i % 5 == 0 ? 20.0 : 6.0) * unit(random);
        if (i % 11 == 0) length *= std::exp2(-20.0 * unit(random));
        const core::Vec3 n{normal(random), normal(random), normal(random)};
        const core::Vec3 d = (length / n.norm()) * n;
        const long double r = std::hypot(
            std::hypot(static_cast<long double>(d.x), static_cast<long double>(d.y)),
            static_cast<long double>(d.z));
        const double mass = 0.1 + unit(random), cutoff = rs * (4.0 + 3.0 * unit(random));
        const ForceSplitKernel split(rs, cutoff, eps, kernel);
        const Exact exact = closed_forms(kernel, r, eps, rs);
        const std::string where = std::string(gravity::softening_kernel_name(kernel)) + ", r/r_s "
            + std::to_string(length / rs) + ", eps/r_s " + std::to_string(eps / rs);

        const core::Vec3 a = split.short_range_acceleration(d, mass);
        // M < 1.6e-15 is left out from q = 12 on.
        const long double size = G * mass
            * (exact.force_size + (r >= 12 * rs ? 1.6e-15L / tolerance / (r * r * r) : 0));
        for (const auto axis : {&core::Vec3::x, &core::Vec3::y, &core::Vec3::z}) {
            const long double error = std::abs(a.*axis - G * mass * d.*axis * exact.force);
            const long double scale = size * std::abs(d.*axis);
            check(error <= tolerance * scale, "force of " + where);
            if (r < 12 * rs) worst[0] = std::max(worst[0], error / scale);
        }
        const core::Vec3 b = split.short_range_acceleration({-d.x, -d.y, -d.z}, mass);
        check(b.x == -a.x && b.y == -a.y && b.z == -a.z, "a(-d) is not -a(d) for " + where);

        const double radius = static_cast<double>(r);
        const double potential = split.short_range_potential_correction(radius);
        if (radius >= cutoff) {
            check(potential == 0.0, "potential beyond the cutoff for " + where);
        } else {
            const long double shift = closed_forms(kernel, cutoff, eps, rs).potential;
            const long double error = std::abs(
                potential - (closed_forms(kernel, radius, eps, rs).potential - shift));
            check(error <= tolerance / 6 * exact.potential_size, "potential of " + where);
            worst[1] = std::max(worst[1], error / exact.potential_size);
        }
    }
    std::cout << "random pairs: largest error of a force "
              << static_cast<double>(worst[0] / u) << " u of its terms, of a potential "
              << static_cast<double>(worst[1] / u) << " u\n";
}

struct Reference {
    SofteningKernel kernel;
    double rs, eps, dx, dy, dz;  // the cutoff is 4.5 r_s, the mass 1
    double ax, ay, az, potential;
};

void check_references() {
    constexpr auto c2 = SofteningKernel::WendlandC2, spline = SofteningKernel::CubicSpline;
    for (const Reference& c : {
             // r / H = 0.17, 0.97 and 1.67; far inside H at r = 10 r_s; along no axis.
             Reference{c2, 1, 0.1, 0.05, 0, 0, 975.3447662451046414, 0, 0, 8.830500290904236161},
             Reference{c2, 1, 0.1, 0x1.28f5c28f5c28fp-2, 0, 0, 510.2616184248157292, 0, 0,
                       2.887690411651967357},
             Reference{c2, 1, 0.1, 0.5, 0, 0, 170.0938872763911074, 0, 0, 1.447022171533152545},
             Reference{c2, 0.2, 1, 2, 0, 0, -0.7620740001055105707, 0, 0, 0},
             Reference{c2, 0x1.aaaaaaaaaaaabp-3, 0.025, 0x1.eb851eb851eb8p-6, -0x1.47ae147ae147bp-5,
                       0x1.999999999999ap-5, 3636.289187390303307, -4848.385583187071356,
                       6060.481978983839405, 11.45823694374732006},
             // r / H = 0.18, 0.89, 0.97 and 1.79; as above.
             Reference{spline, 1, 0.1, 0.05, 0, 0, 942.6497206458719552, 0, 0,
                       8.858929458186287620},
             Reference{spline, 1, 0.1, 0.25, 0, 0, 685.9525522554563760, 0, 0,
                       3.438242313558306390},
             Reference{spline, 1, 0.1, 0x1.161e4f765fd8bp-2, 0, 0, 581.9683686923944013, 0, 0,
                       3.120819302854754755},
             Reference{spline, 1, 0.1, 0.5, 0, 0, 170.0938872763911074, 0, 0,
                       1.447022171533152545},
             Reference{spline, 0.2, 1, 2, 0, 0, -0.6847613132443669069, 0, 0, 0},
             Reference{spline, 0x1.aaaaaaaaaaaabp-3, 0.025, 0x1.89374bc6a7efap-6,
                       -0x1.0624dd2f1a9fcp-5, 0x1.47ae147ae147bp-5, 5603.078855573674280,
                       -7470.771807431565707, 9338.464759289457133, 14.97171541150359418}}) {
        const ForceSplitKernel split(c.rs, 4.5 * c.rs, c.eps, c.kernel);
        const core::Vec3 d{c.dx, c.dy, c.dz};
        const double r = d.norm();
        const core::Vec3 error =
            split.short_range_acceleration(d, 1.0) - core::Vec3{c.ax, c.ay, c.az};
        const std::string where = std::string(gravity::softening_kernel_name(c.kernel))
            + " at r = " + std::to_string(r);
        check(error.norm() <= 1e-14 * cosmology::units::G / (r * r), "reference force of " + where);
        check(std::abs(split.short_range_potential_correction(r) - c.potential) <= 1e-14 / r,
              "reference potential of " + where);
    }
    for (const auto& [r, eps, expected] : {
             std::array{0.25, 0.3, 0x1.8fe8d31b7effap0}, std::array{0.0, 10.0, -0x1.61d72d574bd23p-5},
             std::array{0.0, 0.5, 0x1.0fd79230b3246p0}}) {
        check(std::abs(ForceSplitKernel(1.0, 1.0, eps).short_range_potential_correction(r)
                       - expected) <= 1e-14,
              "reference potential of plummer at r = " + std::to_string(r));
    }
}

void check_derivatives() {
    const double eps = 0.1;
    for (const auto kernel : kernels) {
        const ForceSplitKernel split(1.0, 4.5, eps, kernel);
        // Around H / 2 = 0.14 and H = 0.28 of the spline, and H = 0.3 of C2.
        for (const double r : {0.05, 0.139, 0.141, 0.2, 0.279, 0.281, 0.299, 0.301, 1.0, 3.0}) {
            const double step = r * 0x1p-17;
            const long double slope =
                (static_cast<long double>(split.short_range_potential_correction(r + step))
                 - split.short_range_potential_correction(r - step)) / (2 * step);
            const long double force = split.short_range_acceleration({r, 0, 0}, 1.0).x / G;
            check(std::abs(slope + force) <= 1e-7L * force,
                  std::string(gravity::softening_kernel_name(kernel))
                      + ": the potential does not differentiate to the force at r = "
                      + std::to_string(r));
        }
        const core::Vec3 a = split.short_range_acceleration({0.2, 0.0, -0.0}, 1.0);
        const core::Vec3 zero = split.short_range_acceleration({0.0, 0.0, 0.0}, 1.0);
        for (const double component : {a.y, a.z, zero.x, zero.y, zero.z}) {
            check(core::portable_bit_cast<std::uint64_t>(component) == 0,
                  "a zero component of d does not give +0");
        }
        check(gravity::parse_softening_kernel(gravity::softening_kernel_name(kernel)) == kernel,
              "a kernel name does not round-trip");
    }
    check(!gravity::parse_softening_kernel("Wendland_C2") && !gravity::parse_softening_kernel(""),
          "a wrong kernel name was accepted");
}

} // namespace

int main() {
    if constexpr (wide) check_tables();
    check_random_pairs();
    check_references();
    check_derivatives();
    return failures == 0 ? 0 : 1;
}
