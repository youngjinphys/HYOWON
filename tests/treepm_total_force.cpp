// The summed TreePM force, mesh long range plus tree short range.
//
// 1. Pairs, against an Ewald sum with the softening of the pair itself. With
//    theta = 0 the tree sums the pairs within the cutoff directly. The two legs
//    cancel their split terms only if both use the same split scale and the same
//    Gaussian; what remains is mainly the error of the mesh.
// 2. A clustered distribution with theta = 0.5 against theta = 0, with nodes that
//    act as monopoles; tree_second_moment covers the second moment.
//
// Both thresholds are observed values with a margin, not derived bounds.
#include "hyowon/config/simulation_parameters.hpp"
#include "hyowon/core/particle_store.hpp"
#include "hyowon/cosmology/units.hpp"
#include "hyowon/gravity/softening_kernel.hpp"
#include "hyowon/gravity/treepm_solver.hpp"
#include "hyowon/mesh/mesh_geometry.hpp"
#include "hyowon/runtime/thread_policy.hpp"

#include <algorithm>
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
using gravity::SofteningKernel;
using Vector = std::array<double, 3>;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

// One mesh cell is the unit of length.
constexpr std::size_t mesh_size = 64;
constexpr double box = 64.0;
constexpr double split_scale = 2.5;
constexpr double cutoff = 7.0 * split_scale;
constexpr double softening = 1.0;
// In units of G m / r^2. The largest error is 3.95e-3. The two compact kernels
// differ by up to 1.0e-2 on these pairs, so one is not taken for the other.
constexpr double pair_tolerance = 0.005;

double norm(const Vector& v) { return std::hypot(v[0], v[1], v[2]); }

// Acceleration per unit G m toward a source at separation d and all its
// periodic images, with the mean density removed. The box is the unit of
// length inside. The ideal infinite Ewald sum does not depend on alpha.
// The finite reference below checks agreement at alpha=2 and 2.6.
Vector ewald(const Vector& d, double alpha) {
    constexpr double pi = std::numbers::pi;
    Vector sum{};
    for (int i = -3; i <= 3; ++i) {
        for (int j = -3; j <= 3; ++j) {
            for (int k = -3; k <= 3; ++k) {
                const Vector v{d[0] / box + i, d[1] / box + j, d[2] / box + k};
                const double r = norm(v), x = alpha * r;
                const double weight =
                    (std::erfc(x) + 2.0 * x / std::sqrt(pi) * std::exp(-x * x)) / (r * r * r);
                for (std::size_t axis = 0; axis < 3; ++axis) sum[axis] += weight * v[axis];
            }
        }
    }
    for (int i = -6; i <= 6; ++i) {
        for (int j = -6; j <= 6; ++j) {
            for (int k = -6; k <= 6; ++k) {
                const int square = i * i + j * j + k * k;
                if (square == 0) continue;
                const double phase = 2.0 * pi * (i * d[0] + j * d[1] + k * d[2]) / box;
                const double weight = 2.0 / square * std::sin(phase)
                    * std::exp(-pi * pi * square / (alpha * alpha));
                const std::array<int, 3> mode{i, j, k};
                for (std::size_t axis = 0; axis < 3; ++axis) sum[axis] += weight * mode[axis];
            }
        }
    }
    for (double& value : sum) value /= box * box;
    return sum;
}

// Local softened-to-Newtonian pair-force ratio used with the finite reference.
// Plummer is corrected only within the cutoff; compact kernels reach the
// Newtonian force at their support radii.
double softening_factor(SofteningKernel kernel, double r) {
    if (kernel == SofteningKernel::Plummer) {
        return r < cutoff ? std::pow(r / std::hypot(r, softening), 3) : 1.0;
    }
    const bool wendland = kernel == SofteningKernel::WendlandC2;
    const double u = r / ((wendland ? 3.0 : 2.8) * softening);
    if (u >= 1.0) return 1.0;
    const double cube = u * u * u;
    if (wendland) return cube * (14.0 + u * u * (-84.0 + u * (140.0 + u * (-90.0 + u * 21.0))));
    if (u < 0.5) return cube * (32.0 / 3.0 + u * u * (-192.0 / 5.0 + u * 32.0));
    return cube * (64.0 / 3.0 + u * (-48.0 + u * (192.0 / 5.0 - u * 32.0 / 3.0))) - 1.0 / 15.0;
}

gravity::TreePMSolver make_solver(SofteningKernel kernel, double theta) {
    config::GravityParams gravity;
    gravity.solver = "TreePM";
    gravity.deconvolve_cic = true;
    gravity.eps = softening;
    gravity.theta = theta;
    gravity.tree_multipole = gravity::TreeMultipole::Monopole;
    gravity.split_scale_cells = split_scale;
    gravity.cutoff_multiplier = cutoff / split_scale;
    gravity.softening_kernel = kernel;
    config::ICParams ic;
    ic.mode = "snapshot";
    ic.snapshot_file = "unused.hdf5";
    return gravity::TreePMSolver(
        config::SimulationParameters(
            {.h = 0.7, .omega_m = 0.3, .omega_lambda = 0.7, .omega_b = 0.05, .sigma8 = 0.8,
             .n_s = 0.96},
            {.L = box, .N = 4, .N_mesh = mesh_size}, gravity,
            {.z_start = 9.0, .z_final = 0.0, .delta_ln_a = 0.03}, ic, {}, {}, {}, {}),
        mesh::MeshGeometry(box, mesh_size));
}

std::vector<Vector> accelerations(
    gravity::TreePMSolver& solver,
    const std::vector<Vector>& positions,
    const std::vector<double>& masses) {
    core::ParticleStore particles;
    particles.resize(positions.size());
    const std::array x{particles.get_positions_x(), particles.get_positions_y(),
                       particles.get_positions_z()};
    const std::array a{particles.get_accelerations_x(), particles.get_accelerations_y(),
                       particles.get_accelerations_z()};
    for (std::size_t i = 0; i < positions.size(); ++i) {
        particles.get_masses()[i] = masses[i];
        particles.get_ids()[i] = i;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            x[axis][i] = positions[i][axis] - box * std::floor(positions[i][axis] / box);
            a[axis][i] = 0.0;  // compute_forces adds to it
        }
    }
    (void)solver.compute_forces(particles, false);
    std::vector<Vector> result(positions.size());
    for (std::size_t i = 0; i < result.size(); ++i) result[i] = {a[0][i], a[1][i], a[2][i]};
    return result;
}

void check_pairs(SofteningKernel kernel) {
    const std::string name(gravity::softening_kernel_name(kernel));
    // Inside the compact supports of 3 and 2.8 cells, between them and the
    // cutoff, and beyond it. Some pairs cross the box faces.
    const std::array<Vector, 12> separations{{
        {0.7, 0.0, 0.0},   {0.0, -1.6, 0.0},   {1.1, 1.2, -0.9},
        {0.0, 0.0, 3.1},   {-4.4, 0.0, 0.0},   {0.0, 6.3, 0.0},
        {3.7, -4.1, 5.2},  {0.0, 0.0, 9.5},    {13.2, 0.0, 0.0},
        {0.0, 0.0, -18.5}, {14.3, 12.6, -9.8}, {-24.0, 0.0, 0.0},
    }};
    const Vector origin{10.3, 55.65, 31.9};
    const std::vector<double> masses{1.0, 2.5};
    auto solver = make_solver(kernel, 0.0);
    double largest = 0.0;
    for (const Vector& separation : separations) {
        const double r = norm(separation);
        const Vector newtonian = ewald(separation, 2.0);
        const Vector repeated = ewald(separation, 2.6);
        const double softened = (softening_factor(kernel, r) - 1.0) / (r * r * r);
        Vector other;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            require(std::abs(newtonian[axis] - repeated[axis]) * r * r < 1e-11,
                    "the Ewald reference depends on its splitting parameter");
            other[axis] = origin[axis] + separation[axis];
        }
        const auto force = accelerations(solver, {origin, other}, masses);
        for (std::size_t p = 0; p < 2; ++p) {
            const double strength = (p == 0 ? 1.0 : -1.0) * cosmology::units::G * masses[1 - p];
            Vector difference;
            for (std::size_t axis = 0; axis < 3; ++axis) {
                difference[axis] = force[p][axis]
                    - strength * (newtonian[axis] + softened * separation[axis]);
            }
            const double error = norm(difference) * r * r / std::abs(strength);
            largest = std::max(largest, error);
            require(error < pair_tolerance,
                    name + " force error " + std::to_string(error) + " of G m / r^2 at r = "
                        + std::to_string(r) + " cells");
        }
    }
    std::cout << name << ": pair forces within " << largest << " of G m / r^2\n";
}

void check_multipoles() {
    // Normal deviates by Box and Muller: std::normal_distribution is free to
    // give other placements in another standard library.
    std::mt19937_64 random(3);
    const auto uniform = [&] { return (static_cast<double>(random() >> 11) + 0.5) * 0x1p-53; };
    const auto normal = [&] {
        const double radius = std::sqrt(-2.0 * std::log(uniform()));
        return radius * std::cos(2.0 * std::numbers::pi * uniform());
    };
    std::vector<Vector> positions(3000);
    for (std::size_t i = 0; i < positions.size(); ++i) {
        for (double& x : positions[i]) x = 32.0 + (i % 2 == 0 ? 2.0 : 8.0) * normal();
    }
    const std::vector<double> masses(positions.size(), 1.0);
    auto pair_sum = make_solver(SofteningKernel::Plummer, 0.0);
    auto tree = make_solver(SofteningKernel::Plummer, 0.5);
    const auto expected = accelerations(pair_sum, positions, masses);
    const auto observed = accelerations(tree, positions, masses);
    double error = 0.0, scale = 0.0;
    for (std::size_t i = 0; i < positions.size(); ++i) {
        for (std::size_t axis = 0; axis < 3; ++axis) {
            error += std::pow(observed[i][axis] - expected[i][axis], 2);
            scale += std::pow(expected[i][axis], 2);
        }
    }
    const double rms = std::sqrt(error / scale);
    std::cout << "theta 0.5: rms force error " << rms << '\n';
    // No difference at all would mean that no node acted as a multipole. It is
    // 0.0035 here. 32 other placements gave 0.0031 to 0.0040, and 0.0041 to 0.0053
    // when the opening criterion ignored how far the centre of mass of a node lies
    // from its middle.
    require(rms > 0.0 && rms < 0.004, "wrong multipole forces, rms error " + std::to_string(rms));
}

} // namespace

int main() {
    try {
        // Parallel code is covered, with at most four threads.
        (void)runtime::configure_host_threads(0, 4);
        check_pairs(SofteningKernel::Plummer);
        check_pairs(SofteningKernel::WendlandC2);
        check_pairs(SofteningKernel::CubicSpline);
        check_multipoles();
    } catch (const std::exception& error) {
        std::cerr << "treepm_total_force: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
