#include "hyowon/halo/fof_membership.hpp"
#include "hyowon/halo/pair_links.hpp"
#include "hyowon/analysis/analysis_request.hpp"
#include "hyowon/analysis/two_point_correlation.hpp"
#include "hyowon/analysis/halo_mass_function.hpp"
#include "hyowon/analysis/halo_shape.hpp"
#include "hyowon/math/periodic_box.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <limits>
#include <cstddef>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using hyowon::core::Vec3;

// Exhaustive graph construction uses the production periodic predicate but no
// spatial grid or traversal shortcut, including at floating-point boundaries.
void check(const std::vector<Vec3>& points, double length, std::size_t minimum) {
    constexpr double box = 10.0;
    hyowon::core::ParticleStore particles;
    particles.resize(points.size());
    for (std::size_t i = 0; i < points.size(); ++i) {
        particles.get_positions_x()[i] = points[i].x;
        particles.get_positions_y()[i] = points[i].y;
        particles.get_positions_z()[i] = points[i].z;
        particles.get_ids()[i] = points.size() - i;
    }
    std::vector<std::size_t> parent(points.size());
    std::iota(parent.begin(), parent.end(), 0);
    const auto root = [&](std::size_t i) {
        while (parent[i] != i) i = parent[i];
        return i;
    };
    for (std::size_t i = 0; i < points.size(); ++i) {
        for (std::size_t j = i + 1; j < points.size(); ++j) {
            if (hyowon::math::minimum_image_distance_to_radius_compare(
                    points[i], points[j], box, length) <= 0) {
                parent[root(i)] = root(j);
            }
        }
    }
    std::vector<std::vector<std::size_t>> expected(points.size());
    for (std::size_t i = 0; i < points.size(); ++i) expected[root(i)].push_back(i);
    expected.erase(std::remove_if(expected.begin(), expected.end(),
        [=](const auto& group) { return group.size() < minimum; }), expected.end());
    for (auto& group : expected) std::reverse(group.begin(), group.end());
    std::sort(expected.begin(), expected.end(), [&](const auto& a, const auto& b) {
        if (a.size() != b.size()) return a.size() > b.size();
        return particles.get_ids()[a.front()] < particles.get_ids()[b.front()];
    });
    const auto actual =
        hyowon::halo::find_fof_memberships(particles, box, length, minimum);
    if (actual.size() != expected.size()) throw std::runtime_error("component count mismatch");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (actual[i].id != i || actual[i].particle_indices != expected[i])
            throw std::runtime_error("membership or ordering mismatch");
    }
}

// Three exact periodic distances {1,1,2}; the upper cutoff is excluded.
void check_two_point() {
    using namespace hyowon::analysis;
    const std::array<Vec3,3> points{{{0,0,0},{3,0,0},{2,0,0}}};
    const auto xi = compute_two_point_correlation(points,4.,{0.,2.,2,false});
    const double pi=std::numbers::pi;
    auto near=[](double a,double b){return std::abs(a-b)<1.e-14;};
    if (xi.point_count!=3 || xi.pair_count_in_range!=2
        || xi.bins[0].pair_count!=0 || xi.bins[1].pair_count!=2
        || !near(xi.bins[0].expected_pair_probability,pi/48.)
        || !near(xi.bins[1].expected_pair_probability,7.*pi/48.)
        || xi.bins[0].xi!=-1.
        || !near(xi.bins[1].xi,32./(7.*pi)-1.)) {
        throw std::runtime_error("Two-point periodic shell normalization or boundary failed");
    }
    const auto log=compute_two_point_correlation(points,4.,{1.,2.,1,true});
    if (log.pair_count_in_range!=2 || !near(log.bins[0].xi,32./(7.*pi)-1.))
        throw std::runtime_error("Two-point logarithmic shell failed");
    const auto two=compute_two_point_correlation(points,4.,{.375,1.5,2,true});
    if (!near(two.bins[0].radius_high,.75) || !near(two.bins[0].radius_midpoint,std::sqrt(.375*.75)))
        throw std::runtime_error("Two-point logarithmic bin edges are not spaced by a constant factor");

    require_two_point_radius_support(4.,2.);
    bool refused=false;
    try { require_two_point_radius_support(4.,std::nextafter(2.,3.)); }
    catch (const std::invalid_argument&) { refused=true; }
    if (!refused) throw std::runtime_error("Accepted a two-point radius above half the box");
}

// Exact quarter-unit coordinates exercise both the local-cell stencil and
// the capped grid, including coincident distinct tracers and the periodic seam.
void check_two_point_local_cells() {
    using hyowon::analysis::compute_two_point_correlation;
    constexpr std::array<std::size_t,8> expected{1,6,1,0,2,4,2,3};
    // From the 66 unordered pairs' integer minimum-image squared distances:
    // 19 are in range; two have squared distance 64 and are excluded.
    const auto near = [](double actual, double reference) {
        return std::isfinite(actual)
            && std::abs(actual-reference) <=
                64.*std::numeric_limits<double>::epsilon()*std::abs(reference);
    };
    for (int box_quarters : {128,16384}) {
        const std::array<std::array<int,3>,12> coords{{
            {0,0,0},{0,0,0},{box_quarters-1,0,0},{3,4,0},
            {8,0,0},{7,1,0},{7,7,7},{box_quarters-1,box_quarters-1,box_quarters-1},
            {15,0,0},{17,0,0},{box_quarters/2,box_quarters/2,box_quarters/2},{16,4,0}}};
        std::array<Vec3,12> points{};
        for (std::size_t i=0; i<coords.size(); ++i) {
            points[i]={coords[i][0]*.25,coords[i][1]*.25,coords[i][2]*.25};
        }
        const auto check = [&](const auto& input) {
            const auto result=compute_two_point_correlation(
                input,box_quarters*.25,{0.,2.,8,false});
            if (result.point_count!=12 || result.pair_count_in_range!=19
                || result.bins.size()!=expected.size()) {
                throw std::runtime_error("Two-point local-cell totals differ");
            }
            const double box=box_quarters;
            for (std::size_t j=0; j<expected.size(); ++j) {
                const auto& bin=result.bins[j];
                const double probability=(4.*std::numbers::pi/3.)
                    *static_cast<double>(3*j*j+3*j+1)/(box*box*box);
                const double fraction=static_cast<double>(expected[j])/66.;
                if (bin.radius_low!=j*.25 || bin.radius_high!=(j+1)*.25
                    || bin.radius_midpoint!=(j+.5)*.25
                    || bin.pair_count!=expected[j]
                    || !near(bin.expected_pair_probability,probability)
                    || !near(bin.pair_fraction,fraction)
                    || !near(bin.xi,fraction/probability-1.)
                    || (expected[j]==0 && bin.xi!=-1.)) {
                    throw std::runtime_error("Two-point local-cell bin differs");
                }
            }
        };
        check(points);
        auto reversed=points;
        std::reverse(reversed.begin(),reversed.end());
        check(reversed);
        auto shifted=points;
        for (std::size_t i=0; i<coords.size(); ++i) {
            shifted[i]={((coords[i][0]+3)%box_quarters)*.25,
                        ((coords[i][1]+5)%box_quarters)*.25,
                        ((coords[i][2]+7)%box_quarters)*.25};
        }
        check(shifted);
    }
}

void check_mass_function() {
    using hyowon::analysis::compute_halo_mass_function;
    const std::array<double,5> masses{.5,1.,2.,4.,8.};
    const auto hmf=compute_halo_mass_function(masses,4.,1.,4.,2);
    const double normalizer=64.*std::log(2.);
    if (hmf.volume!=64. || hmf.input_halo_count!=5
        || hmf.underflow_count!=1 || hmf.overflow_count!=1
        || hmf.bins.size()!=2 || hmf.bins[0].count!=1 || hmf.bins[1].count!=2
        || !(std::abs(hmf.delta_ln_mass/std::log(2.)-1.)<=1.e-14)
        || !(std::abs(hmf.bins[0].number_density_per_ln_mass*normalizer-1.)<=1.e-14)
        || !(std::abs(hmf.bins[1].number_density_per_ln_mass*normalizer-2.)<=1.e-14)
        || !(std::abs(hmf.bins[0].poisson_error_per_ln_mass*normalizer-1.)<=1.e-14)
        || !(std::abs(hmf.bins[1].poisson_error_per_ln_mass*normalizer-std::sqrt(2.))<=1.e-14)) {
        throw std::runtime_error("Halo mass function classification or normalization failed");
    }
    const auto empty=compute_halo_mass_function({},4.,1.,4.,2);
    if (empty.volume!=64. || empty.bins.size()!=2
        || empty.input_halo_count!=0 || empty.underflow_count!=0 || empty.overflow_count!=0)
        throw std::runtime_error("Empty halo mass function lost valid metadata");
    for (const auto& bin:empty.bins)
        if (bin.count!=0 || bin.number_density_per_ln_mass!=0.
            || bin.poisson_error_per_ln_mass!=0.)
            throw std::runtime_error("Empty halo catalog returned nonzero density");
    // The request limits the masses, because their quotient must not overflow.
    const auto accepted=[](const char* minimum,const char* maximum) {
        const std::vector<std::string> arguments{"hyowon_analyze","snapshot.hdf5",
            "--output-directory","out","--field-mesh","8","--bins","2",
            "--field-interlacing","single-grid","--field-shot-noise","raw",
            "--field-max-k-fraction-nyquist","1","--fof-linking-length-b","0.2",
            "--fof-min-particles","20","--hmf-min-mass",minimum,
            "--hmf-max-mass",maximum,"--hmf-bins","2"};
        try { return hyowon::analysis::parse_analysis_request(arguments).hmf_bins==2; }
        catch (const std::invalid_argument&) { return false; }
    };
    const auto widest=compute_halo_mass_function(masses,4.,1e-110,1e90,2);
    if (!accepted("1e-100","1e100") || accepted("1e-101","1") || accepted("1","1e101")
        || accepted("2","1")
        || !(std::abs(widest.delta_ln_mass/std::log(1e100)-1.)<=1.e-14))
        throw std::runtime_error("Wrong mass limits of the halo mass function");
}

void check_pair_links() {
    using hyowon::halo::PairLink;
    using hyowon::halo::PairLinkHalo;
    // Stable IDs have consistent particle masses: 1 and 2 have mass 1;
    // 3, 4, 19 and 20 have mass 0.5; 5 and 6 have mass 2; all others 1.
    // Noncatalog particles can appear or disappear from the candidate lists.
    std::vector<PairLinkHalo> earlier{
        {4, {1, 2, 3, 4, 19, 20}},
        {5, {5, 6, 7}},
        {5, {8, 9, 10, 11, 12}},
        {1, {13}},
        {5, {14, 15, 16, 17, 18}}};
    std::vector<PairLinkHalo> later{
        {10, {1, 2, 5, 6, 8, 9, 14, 15}},
        {2, {3, 4, 7}},
        {6, {10, 11, 12, 16, 17, 18}},
        {1, {99}}};
    // Rows are (earlier, later, shared, earlier fraction, later fraction,
    // unique forward match, primary incoming link, ambiguous forward tie).
    // L0's four overlaps have equal counts; mass, then size, then ID decide
    // the primary. E0 ties between L0 and L1, but can still be L1's primary.
    const std::array<PairLink, 8> expected{{
        {0, 0, 2, 1./3, 1./4, false, false, true},
        {0, 1, 2, 1./3, 2./3, false, true, true},
        {1, 0, 2, 2./3, 1./4, true, false, false},
        {1, 1, 1, 1./3, 1./3, false, false, false},
        {2, 0, 2, 2./5, 1./4, false, true, false},
        {2, 2, 3, 3./5, 1./2, true, true, false},
        {4, 0, 2, 2./5, 1./4, false, false, false},
        {4, 2, 3, 3./5, 1./2, true, false, false}}};
    const auto check_links = [&](const std::array<PairLink, 8>& oracle) {
        const auto result = hyowon::halo::link_pair(earlier, later);
        if (result.links.size() != oracle.size()
            || result.unmatched_earlier_candidate_ids != std::vector<std::size_t>{3}
            || result.new_later_candidate_ids != std::vector<std::size_t>{3}) {
            throw std::runtime_error("Stable-ID candidate overlap counts disagree");
        }
        for (std::size_t i = 0; i < oracle.size(); ++i) {
            const auto& actual = result.links[i];
            const auto& ref = oracle[i];
            if (actual.earlier_candidate_id != ref.earlier_candidate_id
                || actual.later_candidate_id != ref.later_candidate_id
                || actual.shared_particle_count != ref.shared_particle_count
                || actual.earlier_shared_fraction != ref.earlier_shared_fraction
                || actual.later_shared_fraction != ref.later_shared_fraction
                || actual.is_unambiguous_forward_match != ref.is_unambiguous_forward_match
                || actual.is_primary_earlier_candidate_for_later != ref.is_primary_earlier_candidate_for_later
                || actual.is_ambiguous != ref.is_ambiguous) {
                throw std::runtime_error("Stable-ID candidate overlap or priority disagrees");
            }
        }
    };
    check_links(expected);
    for (auto& halo : earlier) std::reverse(halo.particle_ids.begin(), halo.particle_ids.end());
    for (auto& halo : later) std::reverse(halo.particle_ids.begin(), halo.particle_ids.end());
    check_links(expected);
    // Change catalog positions, hence candidate IDs: the larger overlap at
    // L1 is now encountered second and must replace the more massive rival.
    std::swap(earlier[0], earlier[1]);
    auto swapped = expected;
    swapped[0] = {0, 0, 2, 2./3, 1./4, true, false, false};
    swapped[1] = {0, 1, 1, 1./3, 1./3, false, false, false};
    swapped[2] = {1, 0, 2, 1./3, 1./4, false, false, true};
    swapped[3] = {1, 1, 2, 1./3, 2./3, false, true, true};
    check_links(swapped);
}

void check_standard_shape_axes() {
    using namespace hyowon;
    constexpr double tolerance = 32.0 * std::numeric_limits<double>::epsilon();
    constexpr std::array<double, 4> masses{4.0, 2.0, 1.0, 8.0};
    constexpr std::array<std::size_t, 4> members{0, 1, 2, 3};
    const std::array<Vec3, 3> axes{{
        {3.0 / 5.0, 4.0 / 5.0, 0.0},
        {-4.0 / 5.0, 3.0 / 5.0, 0.0},
        {0.0, 0.0, 1.0}}};
    const auto axis_matches = [&](Vec3 actual, Vec3 expected) {
        const double same = (actual - expected).norm();
        const double opposite = (actual + expected).norm();
        return std::isfinite(same) && std::isfinite(opposite)
            && std::min(same, opposite) <= tolerance;
    };
    const auto check_placement = [&](Vec3 center, const std::array<Vec3, 4>& points) {
        core::ParticleStore particles;
        particles.resize(points.size());
        for (std::size_t i = 0; i < points.size(); ++i) {
            particles.get_positions_x()[i] = points[i].x;
            particles.get_positions_y()[i] = points[i].y;
            particles.get_positions_z()[i] = points[i].z;
            particles.get_masses()[i] = masses[i];
            particles.get_ids()[i] = i + 1;
        }
        const auto shape = analysis::HaloShapeAnalyzer::compute(
            particles, center, 8.0, members,
            {.use_reduced_tensor = false, .max_iterations = 8,
             .convergence_tolerance = 1.e-14});
        // Orthogonal offsets give unnormalized eigenvalues 25/4, 25/32
        // and 1/16. The central member contributes no directional moment.
        const auto close = [&](double actual, double expected) {
            return std::isfinite(actual) && std::abs(actual - expected) <= tolerance;
        };
        if (shape.status != "computed_converged" || !shape.computed()
            || !shape.converged || shape.iterations != 1
            || shape.particle_count != 4 || shape.directional_particle_count != 3
            || !shape.triaxiality_defined()
            || !close(shape.axis_ratio_b_over_a, std::sqrt(1.0 / 8.0))
            || !close(shape.axis_ratio_c_over_a, 0.1)
            || !close(shape.triaxiality, 175.0 / 198.0)
            || !axis_matches(shape.major_axis, axes[0])
            || !axis_matches(shape.intermediate_axis, axes[1])
            || !axis_matches(shape.minor_axis, axes[2])) {
            throw std::runtime_error("Standard shape tensor axes or ratios disagree with analytic moments");
        }
    };
    check_placement({0.0, 0.0, 0.0}, {{
        {0.75, 1.0, 0.0}, {7.5, 0.375, 0.0},
        {0.0, 0.0, 0.25}, {0.0, 0.0, 0.0}}});
    // Translate the same offsets away from the periodic seam.
    check_placement({4.0, 4.0, 4.0}, {{
        {4.75, 5.0, 4.0}, {3.5, 4.375, 4.0},
        {4.0, 4.0, 4.25}, {4.0, 4.0, 4.0}}});
}

void check_reduced_shape_convergence() {
    using namespace hyowon;
    const auto measure = [](std::span<const Vec3> points, std::span<const double> masses,
                            Vec3 center, double tolerance, int iterations,
                            bool reduced=true) {
        core::ParticleStore particles;
        particles.resize(points.size());
        std::vector<std::size_t> members(points.size());
        std::iota(members.begin(),members.end(),0);
        for (std::size_t i=0;i<points.size();++i) {
            particles.get_positions_x()[i]=points[i].x;
            particles.get_positions_y()[i]=points[i].y;
            particles.get_positions_z()[i]=points[i].z;
            particles.get_masses()[i]=masses[i];
            particles.get_ids()[i]=i+1;
        }
        return analysis::HaloShapeAnalyzer::compute(particles,center,8.,members,
            {.use_reduced_tensor=reduced,.max_iterations=iterations,
             .convergence_tolerance=tolerance});
    };
    // Three independent orthogonal directions have equal reduced weights in
    // this exact fixed-point metric. A small c/a alone is not failure, unless
    // it is at the level of rounding.
    std::array<Vec3,3> orthogonal{{{1.,0.,0.},{0.,.5,0.},{}}};
    const std::array<double,3> equal_mass{1.,1.,1.};
    for (const double height : {0x1p-29, 0x1p-8}) {
        orthogonal[2]={0.,0.,height};
        const auto equal=measure(orthogonal,equal_mass,{0.,0.,0.},1.e-14,8);
        if (!equal.computed() || !equal.converged
            || !(std::abs(equal.axis_ratio_b_over_a/.5-1.)<1.e-12)
            || !(std::abs(equal.axis_ratio_c_over_a/height-1.)<1.e-12)) {
            throw std::runtime_error("Reduced shape lost a finite thin fixed point");
        }
    }
    // With unequal masses the eigenvalue ratios acquire another mass ratio
    // on each update. The initial plain tensor and eight reduced updates
    // give nine factors before the square root; this is not a fixed point.
    const std::array<double,3> unequal_mass{1.,.5,.25};
    const auto unequal=measure(orthogonal,unequal_mass,{0.,0.,0.},1.e-14,8);
    if (unequal.converged || (unequal.computed()
        && (unequal.iterations!=8
            || !(std::abs(unequal.axis_ratio_b_over_a/(.5*std::pow(.5,4.5))-1.)<1.e-11)
            || !(std::abs(unequal.axis_ratio_c_over_a/0x1p-17-1.)<1.e-11)))) {
        throw std::runtime_error("Reduced shape falsely converged or changed diagonal recurrence");
    }
    // Only the rounding of the center of mass lifts it off the plane of three
    // members.
    const std::array<Vec3,3> plane{{{5.1,4.2,4.3},{3.7,4.9,4.1},{3.2,2.9,4.6}}};
    const Vec3 mean=(plane[0]+plane[1]+plane[2])/3.;
    for (const double lift : {0.,0x1p-50,0x1p-34}) {
        const auto flat=measure(plane,equal_mass,mean+Vec3{0.,0.,lift},1.e-3,200);
        if (flat.computed() || flat.status!="rank_deficient_reduced_metric"
            || !measure(plane,equal_mass,mean+Vec3{0.,0.,lift},1.e-3,200,false).computed())
            throw std::runtime_error("Reduced shape of three members about their center");
    }
    // The plain tensor gives c/a = 0.29, and each update divides it by 3.5.
    const std::array<Vec3,4> light{{{5.,4.,4.},{3.5,4.75,4.},{3.5,3.25,4.},{4.,4.25,5.}}};
    const std::array<double,4> light_mass{1.,1.,1.,.125};
    const auto collapsed=measure(light,light_mass,{4.,4.,4.},1.e-3,200);
    if (collapsed.status!="rank_deficient_reduced_metric" || collapsed.iterations!=16) {
        throw std::runtime_error("Reduced shape of near-degenerate members");
    }
}

// Rounding leaves no member of a sphere on a shorter or longer axis.
void check_sphere_shape() {
    hyowon::core::ParticleStore particles;
    particles.resize(6);
    particles.set_uniform_mass(1.0);
    const Vec3 center{16, 16, 16};
    const Vec3 a{2. / 3, 2. / 3, 1. / 3}, b{-2. / 3, 1. / 3, 2. / 3},
        c{1. / 3, -2. / 3, 2. / 3};
    const std::array<Vec3, 6> offsets{a, a * -1, b, b * -1, c, c * -1};
    const std::array<std::size_t, 6> members{0, 1, 2, 3, 4, 5};
    for (const auto i : members) {
        const Vec3 position = center + offsets[i];
        particles.get_positions_x()[i] = position.x;
        particles.get_positions_y()[i] = position.y;
        particles.get_positions_z()[i] = position.z;
        particles.get_ids()[i] = i + 1;
    }
    for (const bool reduced : {false, true}) {
        const auto shape = hyowon::analysis::HaloShapeAnalyzer::compute(
            particles, center, 32.0, members, {reduced, 10, 1e-3});
        if (!shape.converged
            || !(std::abs(shape.axis_ratio_b_over_a - 1) < 1e-14)
            || !(std::abs(shape.axis_ratio_c_over_a - 1) < 1e-14))
            throw std::runtime_error("wrong shape of a sphere");
    }
}

// The rounded columns of this matrix never become exactly orthogonal, so a
// rotation loop that waits for that does not converge. The eigenvalues are 9
// and (13 +- sqrt(153)) / 2.
void check_shape_rounding() {
    hyowon::core::ParticleStore particles;
    particles.resize(3);
    particles.set_uniform_mass(1.0);
    const std::array<Vec3, 3> points{{{3, 0, 1}, {1, 1, 0}, {0, 3, 1}}};
    const std::array<std::size_t, 3> members{0, 1, 2};
    for (const auto i : members) {
        particles.get_positions_x()[i] = points[i].x;
        particles.get_positions_y()[i] = points[i].y;
        particles.get_positions_z()[i] = points[i].z;
        particles.get_ids()[i] = i + 1;
    }
    const auto shape = hyowon::analysis::HaloShapeAnalyzer::compute(
        particles, {}, 32.0, members, {false, 10, 1e-3});
    const double root = std::sqrt(153.0), largest = 13 + root;
    if (!shape.converged
        || !(std::abs(shape.axis_ratio_b_over_a - std::sqrt(18 / largest)) < 1e-14)
        || !(std::abs(shape.axis_ratio_c_over_a - std::sqrt((13 - root) / largest)) < 1e-14))
        throw std::runtime_error("wrong halo shape");
}

int main() {
    try {
        check_shape_rounding();
        check_sphere_shape();
        check_pair_links();
        check_standard_shape_axes();
        check_reduced_shape_convergence();
        check_two_point();
        check_two_point_local_cells();
        check_mass_function();
        check({}, 0.5, 1);
        check({{0.1, 0.1, 0.1}, {9.9, 9.9, 9.9}, {5, 5, 5}}, 0.4, 1);
        check({{0, 0, 0}, {0.8, 0, 0}, {1.6, 0, 0}, {2.4, 0, 0}}, 0.9, 1);
        std::vector<Vec3> dense(200, {1, 1, 1});
        dense.insert(dense.end(), 100, {7, 7, 7});
        check(dense, 0.2, 2);
        std::mt19937_64 rng(712039);
        std::uniform_real_distribution<double> coordinate(0.0, 10.0);
        for (std::size_t trial = 0; trial < 200; ++trial) {
            std::vector<Vec3> points(trial % 65);
            for (auto& p : points) p = {coordinate(rng), coordinate(rng), coordinate(rng)};
            check(points, 0.1 + (trial % 15) * 0.3, 1 + trial % 4);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
