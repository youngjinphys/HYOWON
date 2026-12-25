// The octree build's shortcuts against the exact forms they replace.
//
// 1. Means: range_safe_weighted_mean with the leading-word quotient against
//    the exact search alone, bit for bit, on random weighted sets over wide
//    exponent ranges, on sets built to round near a midpoint and on exact
//    ties (which the quotient must leave to the search).
// 2. Enclosure: axis_extent_enclosed (2Sum certification, then outward
//    rounding) against the expanded-square comparison alone, on random and
//    dyadic inputs and on extents one ulp either side of the parent half.
// 3. Trees: every node of trees built on uniform, clustered,
//    small-box clustered (nodes grown past their nominal cells) and
//    variable-mass particles holds the exact mass sum, the exactly rounded
//    mean computed by the exact search, and a side that encloses its sources
//    and its children's cubes (with their represented half-widths) by the
//    exact comparison.
// 4. Controls: means whose correctly rounded value is known independently,
//    including exact halfway cases that must round to even.
#include "hyowon/core/portable_bit_cast.hpp"
#include "hyowon/core/particle_store.hpp"
#include "hyowon/gravity/octree.hpp"
#include "hyowon/gravity/octree_axis_enclosure.hpp"
#include "hyowon/math/exact_positive_sum.hpp"
#include "hyowon/math/range_safe_weighted_mean.hpp"
#include "hyowon/runtime/thread_policy.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace hyowon;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    if (failures < 20) std::cerr << "FAIL: " << what << '\n';
    ++failures;
}

bool same(double a, double b) {
    return hyowon::core::portable_bit_cast<std::uint64_t>(a) == hyowon::core::portable_bit_cast<std::uint64_t>(b);
}

struct MeanResult {
    double fast;
    double exact;
};

MeanResult means(const std::vector<double>& values, const std::vector<double>& weights) {
    math::ExactPositiveDoubleSum sum;
    for (const double w : weights) sum.add(w);
    const auto value = [&](std::size_t i) { return values[i]; };
    const auto weight = [&](std::size_t i) { return weights[i]; };
    return {math::range_safe_weighted_mean(values.size(), value, weight, sum, true),
            math::range_safe_weighted_mean(values.size(), value, weight, sum, false)};
}

void check_means() {
    std::mt19937_64 random(20261224);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::uniform_int_distribution<int> exponent(-60, 60);
    for (int set = 0; set < 200000; ++set) {
        const std::size_t n = 2 + random() % 7;
        std::vector<double> values(n), weights(n);
        const int scale = exponent(random);
        for (std::size_t i = 0; i < n; ++i) {
            values[i] = std::ldexp(unit(random) - (set % 4 == 0 ? 0.5 : 0.0), scale);
            weights[i] = std::ldexp(0.5 + unit(random), exponent(random) / 4);
        }
        const MeanResult r = means(values, weights);
        check(same(r.fast, r.exact), "random mean, set " + std::to_string(set));
    }
    // Two equal weights: the mean of a and b is (a + b) / 2, a rounding tie
    // when a + b is odd in the last place of the mean's binade.
    for (int i = 0; i < 20000; ++i) {
        const double a = std::ldexp(1.0 + unit(random), exponent(random));
        const double b = std::nextafter(a, 2 * a);
        for (const double w : {1.0, 0.375, 3.0}) {
            const MeanResult r = means({a, b}, {w, w});
            check(same(r.fast, r.exact), "tie mean " + std::to_string(i));
        }
    }
    // Means a few units of the quotient away from a tie. A smaller allowance
    // for the truncated leading words rounds some of them the wrong way.
    for (int i = 0; i < 20000; ++i) {
        const double w = std::ldexp(1.0 + unit(random), -10);
        const double a = 2.0 - std::ldexp(1.0 + unit(random), -9);
        const double b = a + std::round((1.0 + w) / (2.0 * w)) * 0x1p-52;
        const MeanResult r = means({a, b, a}, {1.0, w, std::ldexp(1.0 + unit(random), -62)});
        check(same(r.fast, r.exact), "near-tie mean " + std::to_string(i));
    }
    // Near-cancelling first moments and subnormal or huge results.
    for (const double scale : {0x1p-1060, 0x1p-1020, 0x1p1000}) {
        for (int i = 0; i < 2000; ++i) {
            const std::vector<double> values{scale * (1 + unit(random)),
                                             -scale * (1 + unit(random)), scale * unit(random)};
            const MeanResult r = means(values, {1.0, 1.0, 0.5 + unit(random)});
            check(same(r.fast, r.exact), "extreme mean");
        }
    }
}

void check_enclosure() {
    std::mt19937_64 random(7);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    const auto compare = [&](double c, double p, double h, double parent) {
        check(gravity::detail::axis_extent_enclosed(c, p, h, parent)
                  == gravity::detail::axis_extent_enclosed_accumulated(c, p, h, parent),
              "enclosure");
    };
    for (int i = 0; i < 300000; ++i) {
        const double box = std::ldexp(1.0, static_cast<int>(random() % 40) - 20);
        const int depth = static_cast<int>(random() % 30);
        const double parent = std::ldexp(box, -depth - 1);
        const double center = std::ldexp(std::floor(unit(random) * (1 << 20)) + 0.5, -20) * box;
        const double child = (i % 3 == 0) ? 0.0 : std::ldexp(parent, -1 - static_cast<int>(random() % 3));
        // Dyadic offsets on or near the boundary, and random ones.
        const double reach = parent - child;
        double c = center + (unit(random) < 0.5 ? reach : -reach);
        if (i % 4 == 1) c = std::nextafter(c, unit(random) < 0.5 ? 0.0 : 2 * box);
        if (i % 4 == 2) c = center + (2 * unit(random) - 1) * parent;
        compare(c, center, child, parent);
        compare(c, center, child, std::nextafter(parent, 0.0));
        compare(c, center, child, std::nextafter(parent, 2 * box));
    }
}

void check_tree(int mode) {
    const std::size_t n = 10000;
    // Mode 3 uses a box whose dyadic cell centers are not representable from
    // the first levels on, so rounding makes nodes grow past their nominal
    // cells and the child-cube check has cubes to look at.
    const double box = mode == 3 ? 0.1 : 100.0;
    core::ParticleStore particles;
    particles.resize(n);
    if (mode != 2) particles.set_uniform_mass(0.37);
    std::mt19937_64 random(11 + mode);
    std::normal_distribution<double> gauss;
    std::uniform_real_distribution<double> uniform(0.0, box);
    std::vector<std::array<double, 3>> centers(40);
    for (auto& c : centers) c = {uniform(random), uniform(random), uniform(random)};
    for (std::size_t i = 0; i < n; ++i) {
        std::array<double, 3> x;
        for (std::size_t a = 0; a < 3; ++a) {
            const double raw = mode == 0 ? uniform(random)
                : centers[i % centers.size()][a]
                    + (i % 3 == 0 ? 10.0 : 0.3) * (box / 100.0) * gauss(random);
            double wrapped = std::fmod(raw, box);
            if (wrapped < 0) wrapped += box;
            if (wrapped >= box) wrapped = 0.0;
            x[a] = wrapped;
        }
        particles.get_positions_x()[i] = x[0];
        particles.get_positions_y()[i] = x[1];
        particles.get_positions_z()[i] = x[2];
        particles.get_ids()[i] = i;
        if (mode == 2) particles.get_masses()[i] = 0.5 + std::ldexp(uniform(random), -6);
    }
    gravity::Octree tree;
    tree.build(particles, box, gravity::TreeMultipole::Monopole);
    const auto& nodes = tree.get_nodes();
    const auto& order = tree.get_particle_indices();
    for (const gravity::OctreeNode& node : nodes) {
        const std::span<const gravity::OctreeIndex> sources(
            order.data() + node.particle_begin, node.particle_end - node.particle_begin);
        math::ExactPositiveDoubleSum mass;
        for (const auto i : sources) mass.add(particles.mass_at(i));
        check(same(node.mass, mass.value()), "node mass");
        const auto exact_mean = [&](std::span<const double> position) {
            return math::range_safe_weighted_mean(
                sources.size(), [&](std::size_t k) { return position[sources[k]]; },
                [&](std::size_t k) { return particles.mass_at(sources[k]); }, mass, false);
        };
        check(same(node.center_of_mass.x, exact_mean(particles.get_positions_x()))
                  && same(node.center_of_mass.y, exact_mean(particles.get_positions_y()))
                  && same(node.center_of_mass.z, exact_mean(particles.get_positions_z())),
              "node center of mass");
        const double half = 0.5 * node.side_length;
        const auto& c = node.geometric_center;
        bool enclosed = true;
        for (const auto i : sources) {
            enclosed = enclosed
                && gravity::detail::axis_extent_enclosed_accumulated(
                       particles.get_positions_x()[i], c.x, 0.0, half)
                && gravity::detail::axis_extent_enclosed_accumulated(
                       particles.get_positions_y()[i], c.y, 0.0, half)
                && gravity::detail::axis_extent_enclosed_accumulated(
                       particles.get_positions_z()[i], c.z, 0.0, half);
        }
        check(enclosed, "node side encloses its sources");
        // Each child's cube, center plus its represented half side, lies in
        // the parent's cube on every axis.
        for (gravity::OctreeIndex k = 0; k < node.child_count(); ++k) {
            const gravity::OctreeNode& child = nodes[node.first_child + k];
            const double child_half = 0.5 * child.side_length;
            check(gravity::detail::axis_extent_enclosed_accumulated(
                      child.geometric_center.x, c.x, child_half, half)
                      && gravity::detail::axis_extent_enclosed_accumulated(
                          child.geometric_center.y, c.y, child_half, half)
                      && gravity::detail::axis_extent_enclosed_accumulated(
                          child.geometric_center.z, c.z, child_half, half),
                  "node side encloses its children");
        }
    }
    std::size_t grown = 0;
    for (const gravity::OctreeNode& node : nodes) {
        const int level = static_cast<int>(std::lround(std::log2(box / node.side_length)));
        if (node.side_length != std::ldexp(box, -level)) ++grown;
    }
    if (mode == 3) check(grown > 0, "tree mode 3 has nodes grown past their nominal cells");
    std::cout << "tree mode " << mode << ": " << nodes.size() << " nodes recomputed, "
              << grown << " grown past their nominal cell\n";
}

// Means whose value is known without the code under test.
void check_controls() {
    const auto expect = [&](const MeanResult& r, double value, const std::string& what) {
        check(same(r.fast, value) && same(r.exact, value), "control: " + what);
    };
    // (1 + 3)/2 = 2 and (1 * 1 + 4 * 3)/4 = 3.25, both representable.
    expect(means({1.0, 3.0}, {1.0, 1.0}), 2.0, "equal weights");
    expect(means({1.0, 4.0}, {1.0, 3.0}), 3.25, "unequal weights");
    // (1 + (1 + 2^-52))/2 = 1 + 2^-53 lies halfway between 1 and 1 + 2^-52:
    // ties to even gives 1. (1 + 2^-52) and (1 + 2^-51): halfway between
    // 1 + 2^-52 and 1 + 2^-51 is 1 + 3 * 2^-53; to even gives 1 + 2^-51.
    expect(means({1.0, 1.0 + 0x1p-52}, {1.0, 1.0}), 1.0, "tie to even, down");
    expect(means({1.0 + 0x1p-52, 1.0 + 0x1p-51}, {1.0, 1.0}), 1.0 + 0x1p-51,
           "tie to even, up");
    // One third of the way from 1 to 1 + 2^-52 rounds to 1, two thirds up.
    expect(means({1.0, 1.0 + 0x1p-52}, {2.0, 1.0}), 1.0, "below half");
    expect(means({1.0, 1.0 + 0x1p-52}, {1.0, 2.0}), 1.0 + 0x1p-52, "above half");
    // Cancelling moments give +0.
    expect(means({-3.0, 3.0}, {1.0, 1.0}), 0.0, "zero");
#if defined(__SIZEOF_INT128__)
    // If the quotient never decided, every comparison here would test the
    // search against itself. It must decide 13 * 2^1073 / 1 * 2^-1075 = 3.25.
    math::detail::Limbs<68> numerator{};
    math::detail::Limbs<math::ExactPositiveDoubleSum::limb_count> denominator{};
    math::detail::add_shifted(numerator, std::uint64_t{13}, 1073U);
    denominator[0] = 1;
    double rounded = 0.0;
    check(math::detail::leading_word_rounded_mean(numerator, denominator, rounded)
              && same(rounded, 3.25),
          "control: the quotient decides a clear case");
#endif
}

} // namespace

int main() {
    (void)runtime::configure_host_threads(1);
    check_controls();
    check_means();
    check_enclosure();
    for (int mode = 0; mode < 4; ++mode) check_tree(mode);
    if (failures != 0) {
        std::cerr << "octree build identity: " << failures << " failures\n";
        return 1;
    }
    return 0;
}
