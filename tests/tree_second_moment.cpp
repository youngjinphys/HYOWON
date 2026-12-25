// The force of accepted tree nodes against direct sums of pair forces that are
// written out here, for gravity.tree_multipole = monopole and second_moment.
//
// 1. One node of 40 sources at a fixed distance, halved twice in size. The
//    ideal first possible omitted Taylor terms are quadratic for the monopole
//    and cubic with the exact second moment. In this fixture, ratios near 4
//    and 8 are expected. A wrong moment, kernel derivative or trace can leave
//    a second-order error. The distances lie inside and outside
//    the split scale, at, beside and between the joints of the compact
//    kernels, and across a face of the box. At a joint the pieces agree, so
//    only the distances beside it show a joint in the wrong place.
// 2. All nodes that act on particles of a clustered set at theta = 0.5.
#include "hyowon/config/simulation_parameters.hpp"
#include "hyowon/core/particle_store.hpp"
#include "hyowon/cosmology/units.hpp"
#include "hyowon/gravity/octree.hpp"
#include "hyowon/gravity/softening_kernel.hpp"
#include "hyowon/gravity/tree_walk.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace hyowon;
using core::Vec3;
using gravity::SofteningKernel;
using gravity::TreeMultipole;

constexpr double box = 1.0;
constexpr double split_scale = 5.0 / 64.0;
constexpr double cutoff = 4.5 * split_scale;

struct Source {
    Vec3 position;
    double mass;
};

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

long double support_of(SofteningKernel kernel, double eps) {
    return gravity::softening_kernel_support_over_eps(kernel).value_or(3.0L) * eps;
}

// Force on a unit mass at the target, per G: the softened pair force minus the
// Gaussian long-range one, for the nearest image of each source in the cutoff.
Vec3 direct_sum(const std::vector<Source>& sources, const Vec3& target, SofteningKernel kernel,
                double eps) {
    std::array<long double, 3> sum{};
    for (const Source& source : sources) {
        std::array<long double, 3> d{
            static_cast<long double>(source.position.x) - target.x,
            static_cast<long double>(source.position.y) - target.y,
            static_cast<long double>(source.position.z) - target.z};
        for (long double& x : d) x -= std::round(x);
        const long double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        const long double r = std::sqrt(r2);
        if (r == 0.0L || r >= cutoff) continue;
        const long double u = r / support_of(kernel, eps);
        long double mass = 1.0L;  // the fraction of the softened source inside r
        if (kernel == SofteningKernel::Plummer) {
            mass = std::pow(r2 / (r2 + static_cast<long double>(eps) * eps), 1.5L);
        } else if (u < 1.0L && kernel == SofteningKernel::WendlandC2) {
            mass = std::pow(u, 3) * (14 + u * u * (-84 + u * (140 + u * (-90 + 21 * u))));
        } else if (u < 0.5L) {
            mass = std::pow(u, 3) * (32 / 3.0L + u * u * (-38.4L + 32 * u));
        } else if (u < 1.0L) {
            mass = std::pow(u, 3) * (64 / 3.0L + u * (-48 + u * (38.4L - 32 / 3.0L * u)))
                - 1 / 15.0L;
        }
        const long double y = r / (2 * split_scale);
        mass -= std::erf(y)
            - 2 * y * std::numbers::inv_sqrtpi_v<long double> * std::exp(-y * y);
        for (std::size_t axis = 0; axis < 3; ++axis) {
            sum[axis] += source.mass * mass * d[axis] / (r2 * r);
        }
    }
    return {static_cast<double>(sum[0]), static_cast<double>(sum[1]), static_cast<double>(sum[2])};
}

config::SimulationParameters parameters(SofteningKernel kernel, double eps, double theta) {
    config::GravityParams gravity;
    gravity.solver = "TreePM";
    gravity.eps = eps;
    gravity.theta = theta;
    gravity.split_scale_cells = 16 * split_scale;
    gravity.cutoff_multiplier = cutoff / split_scale;
    gravity.softening_kernel = kernel;
    config::ICParams ic;
    ic.mode = "snapshot";
    ic.snapshot_file = "unused.hdf5";
    return config::SimulationParameters(
        {.h = 0.7, .omega_m = 0.3, .omega_lambda = 0.7, .omega_b = 0.05, .sigma8 = 0.8,
         .n_s = 0.96},
        {.L = box, .N = 4, .N_mesh = 16}, gravity,
        {.z_start = 9.0, .z_final = 0.0, .delta_ln_a = 0.03}, ic, {}, {}, {}, {});
}

struct Walk {
    core::ParticleStore particles;
    gravity::Octree tree;
    gravity::TreeWalkDiagnostics counts;

    Walk(const std::vector<Source>& sources, TreeMultipole multipole) {
        particles.resize(sources.size());
        for (std::size_t i = 0; i < sources.size(); ++i) {
            particles.get_positions_x()[i] = sources[i].position.x;
            particles.get_positions_y()[i] = sources[i].position.y;
            particles.get_positions_z()[i] = sources[i].position.z;
            particles.get_masses()[i] = sources[i].mass;
            particles.get_ids()[i] = i;
        }
        tree.build(particles, box, multipole);
    }

    Vec3 force(const config::SimulationParameters& config, std::size_t target) {
        std::vector<gravity::TreeWalkStackEntry> stack;
        stack.reserve(tree.traversal_stack_bound());
        counts = {};
        return gravity::TreeWalk(tree, particles, config).force(target, stack, counts)
            / cosmology::units::G;
    }
};

// The node fills the dyadic cell at `corner`; the target lies at -displacement
// from the center of mass of its sources.
void check_order(SofteningKernel kernel, double eps, const Vec3& corner, const Vec3& displacement) {
    std::mt19937_64 random(5);
    std::array<std::array<double, 3>, 2> error{};
    std::vector<Vec3> shape{{0.01, 0.01, 0.01}, {0.99, 0.99, 0.99}};
    while (shape.size() < 40) {
        shape.push_back({std::ldexp(random() >> 11, -53), std::ldexp(random() >> 11, -53),
                         std::ldexp(random() >> 11, -53)});
    }
    for (std::size_t level = 0; level < 3; ++level) {
        const double side = std::ldexp(1.0, -6 - static_cast<int>(level));
        std::vector<Source> sources{{{}, 1.0}};
        Vec3 center;
        double total = 0.0;
        for (std::size_t i = 0; i < shape.size(); ++i) {
            const double mass = 1.0 + static_cast<double>(i % 3);
            sources.push_back({corner + side * shape[i], mass});
            center += mass * sources.back().position;
            total += mass;
        }
        Vec3 target = center / total - displacement;
        for (double* x : {&target.x, &target.y, &target.z}) *x -= std::floor(*x);
        sources[0].position = target;
        const Vec3 exact = direct_sum(sources, target, kernel, eps);
        for (const auto multipole : {TreeMultipole::Monopole, TreeMultipole::SecondMoment}) {
            Walk walk(sources, multipole);
            const Vec3 force = walk.force(parameters(kernel, eps, 1.0), 0);
            require(walk.counts.multipole_nodes_accepted == 1
                        && walk.counts.exact_pairs_evaluated == 0,
                    "the target does not see its sources as one node");
            error[multipole == TreeMultipole::SecondMoment][level] =
                (force - exact).norm() / exact.norm();
        }
    }
    const std::string where = std::string(gravity::softening_kernel_name(kernel)) + ", eps "
        + std::to_string(eps) + ", distance " + std::to_string(displacement.norm());
    std::cout << where << ": errors";
    for (const auto& row : error) {
        for (const double value : row) std::cout << ' ' << value;
        std::cout << (&row == &error[0] ? " (monopole)," : " (second moment)\n");
    }
    for (std::size_t level = 0; level < 2; ++level) {
        const double monopole = error[0][level] / error[0][level + 1];
        const double second = error[1][level] / error[1][level + 1];
        require(monopole > 3.0 && monopole < 5.0 && second > 6.0 && second < 10.0,
                where + ": halving the node divided the error by " + std::to_string(monopole)
                    + " and " + std::to_string(second));
    }
}

void check_clustered(SofteningKernel kernel) {
    constexpr double eps = 0.004;
    std::mt19937_64 random(20261222);
    const auto uniform = [&] { return std::ldexp(random() >> 11, -53); };
    const auto bell = [&] { return uniform() + uniform() + uniform() - 1.5; };
    std::vector<Source> sources;
    for (std::size_t i = 0; i < 1200; ++i) {
        Vec3 x{uniform(), uniform(), uniform()};
        if (i % 2 != 0) {
            const double width = 0.04 * uniform();
            // One of the two clumps lies across the faces of the box.
            x = i % 4 == 1 ? Vec3{0.31, 0.42, 0.57} : Vec3{0.0, 0.99, 0.01};
            x += width * Vec3{bell(), bell(), bell()};
        }
        for (double* y : {&x.x, &x.y, &x.z}) *y -= std::floor(*y);
        sources.push_back({x, 0.5 + uniform()});
    }
    Walk monopole(sources, TreeMultipole::Monopole);
    Walk second(sources, TreeMultipole::SecondMoment);
    require(monopole.tree.get_second_moments().empty(), "a monopole tree holds second moments");
    const auto config = parameters(kernel, eps, 0.5);
    double monopole_error = 0.0, second_error = 0.0;
    for (std::size_t target = 0; target < sources.size(); target += 3) {
        const Vec3 exact = direct_sum(sources, sources[target].position, kernel, eps);
        const auto relative = [&](Walk& walk) {
            return (walk.force(config, target) - exact).norm() / exact.norm();
        };
        monopole_error += std::pow(relative(monopole), 2);
        second_error += std::pow(relative(second), 2);
    }
    const double gain = std::sqrt(monopole_error / second_error);
    std::cout << gravity::softening_kernel_name(kernel)
              << ": the second moment divides the rms error at theta = 0.5 by " << gain << '\n';
    require(gain > 3.0, "the second moment lowers the rms error only by " + std::to_string(gain));
}

} // namespace

int main() {
    try {
        const Vec3 middle{0.5, 0.5, 0.5};
        const Vec3 direction{0.36, -0.48, 0.8};
        for (const auto kernel : {SofteningKernel::Plummer, SofteningKernel::WendlandC2,
                                  SofteningKernel::CubicSpline}) {
            constexpr double small = 1.0 / 1024.0, large = 0.1;
            check_order(kernel, small, middle, 0.06 * direction);
            check_order(kernel, small, middle, 0.28 * direction);
            // The target lies beyond the faces x = 0 and z = 0.
            check_order(kernel, small, {0.0, 0.5, 0.0}, 0.06 * direction);
            for (const double u : {0.2, 0.45, 0.5, 0.55, 0.7, 0.95, 1.0, 1.05}) {
                const double support = static_cast<double>(support_of(kernel, large));
                check_order(kernel, large, middle, u * support * direction);
            }
            check_clustered(kernel);
        }
    } catch (const std::exception& error) {
        std::cerr << "tree_second_moment: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
