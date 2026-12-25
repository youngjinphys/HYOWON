#include "hyowon/analysis/halo_derived_properties.hpp"
#include "hyowon/analysis/halo_spin.hpp"
#include "hyowon/math/exact_positive_sum.hpp"

#include "../src/analysis/exact_halo_moments.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using hyowon::analysis::HaloDerivedPropertyAnalyzer;
using hyowon::analysis::compute_spin;
using hyowon::analysis::moment_detail::Integer;
using hyowon::analysis::moment_detail::dyadic;
using hyowon::analysis::moment_detail::round_moment;
using hyowon::core::ParticleStore;
using hyowon::core::Vec3;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

bool equal(Vec3 a, Vec3 b) {
    return a.x == b.x && a.y == b.y && a.z == b.z;
}

struct Row {
    double mass;
    Vec3 position;
    Vec3 momentum;
};

struct Fixture {
    ParticleStore particles;
    hyowon::halo::FoFMembership membership;
    double mass;
};

Fixture fixture(const std::vector<Row>& rows) {
    Fixture f;
    f.particles.resize(rows.size());
    f.membership.id = 1;
    hyowon::math::ExactPositiveDoubleSum mass;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        f.particles.get_ids()[i] = i + 1;
        f.particles.get_masses()[i] = row.mass;
        f.particles.get_positions_x()[i] = row.position.x;
        f.particles.get_positions_y()[i] = row.position.y;
        f.particles.get_positions_z()[i] = row.position.z;
        f.particles.get_momenta_x()[i] = row.momentum.x;
        f.particles.get_momenta_y()[i] = row.momentum.y;
        f.particles.get_momenta_z()[i] = row.momentum.z;
        f.membership.particle_indices.push_back(i);
        mass.add(row.mass);
    }
    f.mass = mass.value();
    return f;
}

auto derived(const Fixture& f, double a = .5) {
    return HaloDerivedPropertyAnalyzer::compute(f.particles, f.membership, 8., a);
}

auto spin(const Fixture& f, double a = .5, double radius = 3.) {
    return compute_spin(f.particles, {1, 1, 1}, radius, f.mass, 8., a,
        f.membership.particle_indices);
}

void check_rounding() {
    const auto rounded = [](const Integer& n, const Integer& d, int q,
                            double expected, bool root = false) {
        require(round_moment(n, d, q, root) == expected, "exact rounding");
    };
    rounded(0, 4, -2000, 0.0);
    rounded(1, 1, -1075, 0.0);
    rounded(1, 1, -2150, 0.0, true);
    rounded(3, 1, -1075, 0x0.0000000000002p-1022);
    rounded(5, 1, -1075, 0x0.0000000000002p-1022);
    rounded(9, 1, -2150, 0x0.0000000000002p-1022, true);
    rounded(25, 1, -2150, 0x0.0000000000002p-1022, true);
    const Integer even = (Integer(1) << 53) + 1;
    const Integer odd = even + 2;
    rounded(even, 1, -53, 1.);
    rounded(odd, 1, -53, 0x1.0000000000002p+0);
    rounded(-odd, 1, -53, -0x1.0000000000002p+0);
    rounded(even * even, 1, -106, 1., true);
    rounded(odd * odd, 1, -106, 0x1.0000000000002p+0, true);
    rounded((Integer(1) << 54) - 1, 1, -53, 2.);
    rounded(1, 1, 2000, 0x1p1000, true);
    rounded(1, 1, -2000, 0x1p-1000, true);
    rounded(2, 1, -1, 1., true);
    rounded(1, 1, -1999, 0x1.6a09e667f3bcdp-1000, true);
    const double largest = std::numeric_limits<double>::max();
    const auto maximum = dyadic(largest);
    rounded(4 * maximum.significand + 1, 1, maximum.exponent - 2, largest);
    rounded(4 * maximum.significand * maximum.significand + 1,
        1, 2 * maximum.exponent - 2, largest, true);
}

void check_bulk() {
    const double u = 0x1p-52;
    const auto common = fixture({
        {.1, {1, 1, 1}, {1, 27.755, 3}},
        {.2, {1.25, 1, 1}, {1, 27.755, 3}},
        {.7, {1.5, 1, 1}, {1, 27.755, 3}}});
    const auto c = derived(common);
    require(equal(c.mean_momentum, {1, 27.755, 3}), "constant unequal mass mean");
    require(equal(c.velocity_dispersion, {}) &&
        equal(c.angular_momentum_comoving, {}) &&
        spin(common).computed() && spin(common).bullock_lambda == 0,
        "constant momentum has no residual");
    for (bool above : {true, false}) {
        const auto f = fixture({
            {.1, {1, 1, 1}, {1, above ? 1. : std::nextafter(1., 0.), 1}},
            {.1, {1.25, 1, 1}, {1, 1, 1}},
            {.1, {1.5, 1, 1}, {1, above ? 1. + u : 1., 1}}});
        // Equal weights: sigma = sqrt(2) * abs(delta_p)/(3*a).
        const auto d = derived(f);
        require(d.velocity_dispersion.x == 0 && d.velocity_dispersion.z == 0
            && d.velocity_dispersion.y == (above ? 0x1.e2b7dddfefa66p-53
                                               : 0x1.e2b7dddfefa66p-54),
            "adjacent momentum dispersion");
    }
    const auto product = derived(fixture({
        {1 + u, {1, 1, 1}, {0, 1 - u, 0}},
        {1, {1.25, 1, 1}, {0, -1, 0}}}));
    // (1+u)(1-u)-1 = -u², with W=2+u.
    require(product.mean_momentum.y == -0x1.fffffffffffffp-106 &&
        product.mean_velocity.y == -0x1.fffffffffffffp-105,
        "weighted product cancellation");

    const auto all_zero = fixture({
        {1, {1, 1, 1}, {}}, {1, {3, 1, 1}, {}},
        {1, {2, 1, 1}, {0, 1, 0}}});
    require(spin(all_zero).computed() && spin(all_zero).bullock_lambda == 0,
        "nonconstant momenta with zero covariance");
    const auto mixed = fixture({
        {1, {1.25, 1, 1}, {0, 0x1p100, 0}},
        {1, {1.25, 1.125, 1}, {0, -0x1p100, 0}},
        {1, {1, 1, 1}, {0, 1, 0}}});
    require(derived(mixed).mean_momentum.y == 1. / 3., "mixed-sign mean");
    // Exact physical J_z = -1/6 despite the huge cancelling momenta.
    require(spin(mixed).computed() &&
        spin(mixed).bullock_lambda == 0x1.721bc6738db65p-9, "mixed-sign covariance");
    const auto weighted = fixture({
        {0x1p-100, {1, 1, 1}, {0, 1, 0}},
        {1, {1.25, 1, 1}, {0, 0x1p100, 0}},
        {1, {1.5, 1, 1}, {0, 0x1p100, 0}}});
    // J_z = (3/4)(1-2^-100)/(2+2^-100); it is not zero.
    require(spin(weighted).computed() &&
        spin(weighted).bullock_lambda == 0x1.7e764ffa86438p-7, "small-mass covariance");

    std::vector<Row> ordinary{
        {1, {.75, 1, 1.125}, {1,-1,2}},
        {2, {1, 1.125, .875}, {2,0,-1}},
        {1, {1.25, .75, 1.125}, {-1,3,1}}};
    const auto f = fixture(ordinary);
    const auto d = derived(f);
    require(equal(d.center_of_mass, {1,1,1}) &&
        equal(d.mean_momentum, {1,.5,.25}) &&
        equal(d.mean_velocity, {2,1,.5}), "ordinary three-dimensional mean");
    require(equal(d.velocity_dispersion, {std::sqrt(6.),3.,std::sqrt(6.75)}) &&
        equal(d.angular_momentum_comoving, {-1.5,-.5,.5}) &&
        equal(d.specific_angular_momentum_comoving, {-.375,-.125,.125}),
        "ordinary three-dimensional covariance");
    require(spin(f).computed() && spin(f).bullock_lambda == 0x1.2afc0316e1a2p-7,
        "ordinary spin");
    require(spin(f, .1).computed() && spin(f, .1).bullock_lambda == 0x1.4e4655c1fc3b8p-6,
        "represented non-dyadic epoch");
    for (auto& row : ordinary) row.momentum += Vec3{0x1p40, -0x1p40, 0x1p40};
    const auto boosted = fixture(ordinary);
    const auto b = derived(boosted);
    require(equal(b.velocity_dispersion, d.velocity_dispersion) &&
        equal(b.angular_momentum_comoving, d.angular_momentum_comoving) &&
        spin(boosted).bullock_lambda == spin(f).bullock_lambda, "common boost invariance");

    const auto symmetric = derived(fixture({
        {1, {.9375, .6875, .9375}, {1,2,3}},
        {1, {1.0625,1.3125,1.0625}, {1,2,3}}}));
    // Both exact squared distances are 27/256.
    require(symmetric.rms_radius_comoving == 0x1.4c8dc2e423980p-2 &&
        symmetric.max_radius_comoving == symmetric.rms_radius_comoving,
        "RMS and maximum radius use the same distance");
    const auto wrapped = derived(fixture({
        {1, {7.75,1,1}, {0,-1,0}}, {1, {.25,1,1}, {0,1,0}}}));
    require(wrapped.center_of_mass.x == 0 &&
        wrapped.angular_momentum_comoving.z == 1 &&
        wrapped.velocity_dispersion.y == 2, "periodic seam");
}

void check_range_and_status() {
    for (const double momentum : {0x1p900, 0x1p-900}) {
        const auto d = derived(fixture({
            {1, {.75,1,1}, {-momentum,0,0}},
            {1, {1.25,1,1}, {momentum,0,0}}}));
        require(d.velocity_dispersion.x == 2 * momentum, "sqrt before narrowing");
    }
    const double F = std::numeric_limits<double>::max();
    const auto bounded = derived(fixture({
        {0x1p-100, {1,1,1}, {F,0,0}},
        {1, {1.25,1,1}, {-F/2,0,0}}}), 1.);
    require(bounded.velocity_dispersion.x == 0x1.7ffffffffffffp+974,
        "finite dispersion despite broad momentum range");

    const auto f = fixture({
        {0x1p-20, {1,1,1}, {}}, {0x1p-20, {2,1,1}, {0,0x1p-1054,0x1p-1054}}});
    // J_y=-eta/2 and J_z=eta/2, eta=2^-1074; only the norm is admitted.
    const auto subnormal = spin(f, .5, 1.);
    require(subnormal.computed() && subnormal.bullock_lambda == 0x0.0000002708edfp-1022,
        "representable aggregate angular norm");
    const auto singleton = fixture({{.1,{1,1,1},{1,2,3}}});
    require(spin(singleton).status == "single_member_aperture", "single-member status");
}

} // namespace

int main() try {
    check_rounding();
    check_bulk();
    check_range_and_status();
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
