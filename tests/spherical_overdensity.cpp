// Spherical-overdensity crossings, the named masses, maximum circular velocity
// and spin against hand-computed values.
#include "hyowon/halo/standard_so_evaluator.hpp"
#include "hyowon/analysis/halo_vmax.hpp"
#include "hyowon/analysis/halo_spin.hpp"
#include "hyowon/cosmology/units.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <iterator>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using hyowon::core::ParticleStore;
using hyowon::core::Vec3;
using hyowon::cosmology::units::G;
using hyowon::cosmology::units::rho_crit0;
using hyowon::halo::SOCrossing;

constexpr double pi = std::numbers::pi;
constexpr double box = 8;

struct Particle {
    Vec3 position;
    double mass;
    Vec3 momentum{};
};

ParticleStore store(const std::vector<Particle>& rows) {
    ParticleStore particles;
    particles.resize(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& [position, mass, momentum] = rows[i];
        particles.get_positions_x()[i] = position.x;
        particles.get_positions_y()[i] = position.y;
        particles.get_positions_z()[i] = position.z;
        particles.get_momenta_x()[i] = momentum.x;
        particles.get_momenta_y()[i] = momentum.y;
        particles.get_momenta_z()[i] = momentum.z;
        particles.get_masses()[i] = mass;
        particles.get_ids()[i] = i + 1;
    }
    return particles;
}

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

bool close(double value, double expected) {
    return std::abs(value / expected - 1) <= 32 * std::numeric_limits<double>::epsilon();
}

// With this density and overdensity a mass M has its crossing at R^3 = M/pi.
std::vector<std::optional<SOCrossing>> crossings(
    double box_size, const std::vector<Particle>& rows,
    const std::vector<Vec3>& centers = {Vec3{}}) {
    return hyowon::halo::find_so_crossings(
        {box_size, 0.3, 0.7}, store(rows), centers, 0.75, 1.0);
}

void require_crossing(const std::string& label, const std::optional<SOCrossing>& crossing,
                      std::size_t count, double mass) {
    require(crossing && crossing->particle_count == count && close(crossing->mass, mass)
                && close(crossing->radius, std::cbrt(mass / pi)), label);
}

void check_crossings() {
    const auto central = crossings(box, {{{}, pi}});
    require_crossing("central particle", central[0], 1, pi);
    // The radius as computed here, to place shells exactly on it.
    const double r = central[0]->radius;
    require_crossing("shell at the crossing radius",
        crossings(box, {{{}, pi}, {{r, 0, 0}, pi / 2}, {{0, r, 0}, pi / 2}})[0], 3, 2 * pi);
    require_crossing("crossing at half the box", crossings(2 * r, {{{}, pi}})[0], 1, pi);
    require(!crossings(2 * r, {{{}, 9 * pi}})[0], "crossing beyond half the box");

    // The innermost shell counts as a whole. Half of it would be too thin.
    require_crossing("hollow center",
        crossings(box, {{{1, 0, 0}, pi / 2}, {{0, 1, 0}, pi / 2}})[0], 2, pi);
    require(!crossings(box, {{{2, 0, 0}, pi}})[0], "innermost shell below the threshold");

    // The neighbor across the boundary is at 0.5. With the shell at 1.5 the
    // sphere would cross again, at the larger radius cbrt(9).
    const Vec3 distant{4, 4, 4};
    const auto two = crossings(box, {{{}, pi}, {{7.5, 0, 0}, pi}, {{1.5, 0, 0}, 7 * pi},
                                     {distant, pi}}, {{}, distant});
    require_crossing("first crossing", two[0], 2, 2 * pi);
    require_crossing("second center", two[1], 1, pi);

    // The distant particles make an index of 6 cells per axis. The search
    // starts at one cell width and has to widen twice.
    std::vector<Particle> rows{{{}, pi}, {{7.125, 0, 0}, 7 * pi}, {{0, 1.875, 0}, 19 * pi}};
    rows.resize(219, {distant, 1});
    require_crossing("widening search", crossings(box, rows)[0], 3, 27 * pi);
}

// One particle at its seed, at a = 1/2 in a flat background with Omega_m = 0.3.
void check_named_masses() {
    using hyowon::halo::standard_so_mass_requests;
    constexpr double mass = 1e4;
    constexpr double critical = 0.3 + 0.7 / 8;  // rho_crit(a) a^3 / rho_crit0
    const double x = 0.3 / critical - 1;        // Omega_m(a) - 1
    const struct { std::string name; double density, overdensity; } expected[]{
        {"M200m", 0.3, 200},
        {"M200c", critical, 200},
        {"Mvir_BN98", critical, 18 * pi * pi + 82 * x - 39 * x * x}};
    require(standard_so_mass_requests.size() == std::size(expected), "number of named masses");
    const auto got = hyowon::halo::evaluate_standard_so(
        {box, 0.3, 0.7}, store({{{}, mass}}), {{}}, 0.5);
    for (std::size_t i = 0; i < std::size(expected); ++i) {
        const auto& [name, density, overdensity] = expected[i];
        const auto& [reference, threshold, crossing] = got.at(0).measurements[i];
        const double sphere = 4 * pi / 3 * overdensity * density * rho_crit0;
        require(standard_so_mass_requests[i].name == name && close(reference, density * rho_crit0)
                    && close(threshold, overdensity) && crossing && crossing->mass == mass
                    && close(crossing->radius, std::cbrt(mass / sphere)), name);
    }
}

void check_vmax() {
    using hyowon::analysis::compute_vmax;
    // Two particles share the shell at 5/4, one of them across the boundary.
    std::vector<Particle> rows{{{0, 0, 0}, 2}, {{7.25, 1, 0}, 1}, {{0, 0, 1.25}, 1}, {{2, 0, 0}, 1}};
    const auto check = [&](const char* label, double radius, double mass, double a, bool reversed) {
        std::vector<std::size_t> members{0, 1, 2, 3};
        if (reversed) std::reverse(members.begin(), members.end());
        const auto got = compute_vmax(store(rows), {}, box, members, a);
        require(got.computed && got.r_vmax_comoving_Mpc_h == radius
                    && close(got.vmax_km_s, std::sqrt(G * mass / (a * radius))), label);
    };
    check("inner maximum", 1.25, 4, 0.5, false); // M/r = 4/1.25 against 5/2.
    check("reversed members", 1.25, 4, 0.5, true);
    check("physical radius", 1.25, 4, 1, true);
    rows[3].mass = 4; // M/r = 8/2
    check("outer maximum", 2, 8, 0.5, false);
    const std::array<std::size_t, 1> first{0};
    require(!compute_vmax(store(rows), {}, box, first, 0.5).computed, "no shell away from the center");

}

void check_spin() {
    using hyowon::analysis::compute_spin;
    // No net momentum and J = (3, -12, 2) in comoving coordinates.
    const std::vector<Particle> rows{
        {{0, 0, 0}, 4, {-3, -0.5, -0.75}}, {{1, 0, 0}, 1, {0, 2, 0}},
        {{0, 1, 0}, 1, {0, 0, 3}}, {{0, 0, 7}, 2, {6, 0, 0}}};
    const std::array<std::size_t, 4> members{0, 1, 2, 3};
    const auto spin = [&](double a) { return compute_spin(store(rows), {}, 2, 8, box, a, members); };
    // lambda = J / (sqrt(2) M V R), where R is the radius of the aperture.
    const auto expected = [](double a) {
        const double radius = 2 * a;
        return std::sqrt(157.0) / (std::sqrt(2.0) * 8 * std::sqrt(G * 8 / radius) * radius);
    };
    require(close(spin(0.5).bullock_lambda, expected(0.5)), "spin");
    require(close(spin(1).bullock_lambda, expected(1)), "spin at a = 1");
}

} // namespace

int main() try {
    check_crossings();
    check_named_masses();
    check_vmax();
    check_spin();
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
