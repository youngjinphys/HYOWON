// First- and second-order LPT displacements against direct sums over the
// linear modes.
//
// It also requires a finite, nondegenerate normalization and canonical stored
// positions, and reduces each displacement term on the torus separately.
//
// Write delta(q) = sum_m d_m exp(i k_m q) with |m_i| <= K. Then
//   psi1 = sum_m i k_m/k_m^2 d_m exp(i k_m q),
//   psi2 = -sum_m i k_m/k_m^2 S_m exp(i k_m q),
//     S_m = sum_{p+q=m} [1 - (k_p.k_q)^2/(k_p^2 k_q^2)]/2 d_p d_q,
// where m is kept only if |m_i| <= K, and
//   x = q + psi1 + (D2/D1^2) psi2,
//   p = a^2 H [f1 psi1 + f2 (D2/D1^2) psi2].
// The sums use no transform, no product mesh and no sampling grid, so they do
// not share an alias, a scale or a Nyquist convention with the code under
// test. Every product mesh M > 3K that is a multiple of N must reproduce them
// to rounding, including 3K < M <= 4K, where the quadratic product aliases
// outside the retained band and only its projection onto |m_i| <= K is exact.
//
// The sums take the drawn Fourier coefficients d_m and the growth factors
// from the code under test. They check the sampled displacement operator, not
// the random draw, the spectrum normalization or the growth solver.
//
// The checks call LPTDisplacement::apply_to_arrays on the field of
// RandomField::generate, with the amplitude raised so that the second order is
// as large as the first, and InitialConditions::generate on the configured
// amplitude.
#include "hyowon/config/config_loader.hpp"
#include "hyowon/core/particle_store.hpp"
#include "hyowon/cosmology/cosmology_model.hpp"
#include "hyowon/ic/initial_conditions.hpp"
#include "hyowon/ic/linear_power_spectrum.hpp"
#include "hyowon/ic/lpt_displacement.hpp"
#include "hyowon/ic/random_field.hpp"
#include "hyowon/mesh/fft_backend.hpp"
#include "hyowon/mesh/mesh_field.hpp"
#include "hyowon/mesh/mesh_geometry.hpp"
#include "hyowon/runtime/thread_policy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace hyowon;
using Complex = std::complex<double>;
using Vector = std::array<double, 3>;
using Mode = std::array<int, 3>;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

config::SimulationParameters load(std::size_t n, std::size_t k, std::size_t m, int order,
                                  bool disk = false) {
    std::vector<std::string> values = {
        "box.particles_per_dimension=" + std::to_string(n),
        "box.pm_mesh_per_dimension=" + std::to_string(2 * n),
        "ic.mesh_per_dimension=" + std::to_string(m),
        "ic.max_mode_per_axis=" + std::to_string(k),
        "ic.lpt_order=" + std::to_string(order)};
    if (disk) {
        values.push_back("memory.ic_scratch_mode=disk");
        values.push_back("memory.scratch_directory="
                         + std::filesystem::temp_directory_path().string());
    }
    return config::ConfigLoader::load_with_identity(
        "examples/quickstart_generate.toml", values);
}

// The amplitudes of all modes |m_i| <= K, including kz < 0.
class Modes {
public:
    explicit Modes(int k) : k_(k), side_(2 * k + 1), values_(side_ * side_ * side_) {}
    int limit() const { return k_; }
    bool holds(const Mode& m) const {
        return std::all_of(m.begin(), m.end(), [&](int i) { return std::abs(i) <= k_; });
    }
    Complex& operator[](const Mode& m) { return values_[index(m)]; }
    const Complex& operator[](const Mode& m) const { return values_[index(m)]; }
    template <class Body>
    void visit(const Body& body) const {
        for (int x = -k_; x <= k_; ++x)
            for (int y = -k_; y <= k_; ++y)
                for (int z = -k_; z <= k_; ++z)
                    if (x || y || z) body(Mode{x, y, z});
    }

private:
    std::size_t index(const Mode& m) const {
        return ((m[0] + k_) * side_ + m[1] + k_) * side_ + m[2] + k_;
    }
    int k_;
    std::size_t side_;
    std::vector<Complex> values_;
};

double dot(const Mode& a, const Mode& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// The stored half spectrum as Fourier-series coefficients: the inverse
// transform carries 1/M^3, and a mode with kz < 0 is the conjugate of -m.
Modes linear_modes(const mesh::ComplexField& field, const mesh::MeshGeometry& geometry,
                   int k) {
    const int m = int(geometry.grid_size());
    const double scale = 1.0 / (double(m) * m * m);
    Modes modes(k);
    modes.visit([&](const Mode& mode) {
        const bool conjugate = mode[2] < 0;
        const int sign = conjugate ? -1 : 1;
        const auto wrap = [&](int i) { return std::size_t((sign * i + m) % m); };
        const Complex value =
            field[geometry.complex_index(wrap(mode[0]), wrap(mode[1]), wrap(mode[2]))] * scale;
        modes[mode] = conjugate ? std::conj(value) : value;
    });
    return modes;
}

// Displacement shapes of one lattice point, in the order psi1, psi2.
struct Reference {
    Modes linear, quadratic;
    double unit;  // 2 pi / L

    Reference(const Modes& modes, double box)
        : linear(modes), quadratic(modes.limit()), unit(2.0 * std::acos(-1.0) / box) {
        modes.visit([&](const Mode& p) {
            modes.visit([&](const Mode& q) {
                const Mode m{p[0] + q[0], p[1] + q[1], p[2] + q[2]};
                if (!modes.holds(m)) return;
                const double pq = dot(p, q), pp = dot(p, p), qq = dot(q, q);
                quadratic[m] += 0.5 * (1.0 - pq * pq / (pp * qq)) * (modes[p] * modes[q]);
            });
        });
    }

    std::array<Vector, 2> at(const Vector& position) const {
        std::array<Vector, 2> shapes{};
        linear.visit([&](const Mode& m) {
            const double angle = unit
                * (m[0] * position[0] + m[1] * position[1] + m[2] * position[2]);
            const Complex wave = std::polar(1.0, angle) * Complex{0.0, 1.0};
            const double k2 = dot(m, m) * unit * unit;
            const std::array<double, 2> values{
                (linear[m] * wave).real() / k2, -(quadratic[m] * wave).real() / k2};
            for (std::size_t shape = 0; shape < 2; ++shape)
                for (std::size_t axis = 0; axis < 3; ++axis)
                    shapes[shape][axis] += m[axis] * unit * values[shape];
        });
        return shapes;
    }
};

bool positive_finite(double value) { return std::isfinite(value) && value > 0.0; }

// Rms of psi1 and psi2 over 64 points along a line not aligned with the lattice.
std::array<double, 2> rms(const Reference& reference, double box) {
    std::array<double, 2> sums{};
    for (std::size_t i = 0; i < 64; ++i) {
        const auto at = reference.at({0.13 * box * double(i), 0.29 * box * double(i),
                                      0.41 * box * double(i)});
        for (std::size_t shape = 0; shape < 2; ++shape)
            for (double value : at[shape]) sums[shape] += value * value;
    }
    for (double& sum : sums) sum = std::sqrt(sum / 192.0);
    return sums;
}

// Reduce each reference displacement separately: a large whole-box term
// must not erase the small observed residual or another displacement term.
double periodic_residual(double observed, double site, double box,
                         const std::array<double, 2>& terms) {
    double residual = std::remainder(observed - site, box);
    for (double term : terms) {
        if (!std::isfinite(term)) return term;
        residual = std::remainder(residual - std::remainder(term, box), box);
    }
    return residual;
}

struct Factors {
    std::array<double, 2> x, p;  // coefficients of psi1, psi2
    double scale;                // a^2 H
};

// Lambda-CDM factors at the start; the second order is zero at order 1.
Factors start_factors(const config::SimulationParameters& config,
                      const cosmology::CosmologyModel& cosmo, const std::string& label) {
    const double a = 1.0 / (1.0 + config.get_time().z_start);
    const double scale = a * a * cosmo.H(a);
    const double d1 = cosmo.D1(a);
    require(positive_finite(scale) && positive_finite(d1),
            label + ": invalid expansion or growth factor");
    const double ratio2 = cosmo.D2(a) / (d1 * d1);
    // An independent check of the second-order growth convention: at
    // z_start = 9, Omega_m(a) = 0.9977 and D2/D1^2 = -3/7 Omega_m^(-1/143)
    // differs from the Einstein-de Sitter -3/7 by 2e-5.
    require(std::abs(ratio2 / (-3.0 / 7.0) - 1.0) < 1e-3,
            label + ": D2/D1^2 differs from -3/7 at z_start");
    Factors factors{{1.0, ratio2}, {scale * cosmo.f1(a), scale * cosmo.f2(a) * ratio2}, scale};
    if (config.get_ic().lpt_order == 1) factors.x[1] = factors.p[1] = 0.0;
    return factors;
}

// Compare lattice particles (index (ix*N + iy)*N + iz at the corners) with the
// direct sums. psi1 is the rms first-order displacement of the reference.
void compare(const std::string& label, std::size_t n, double box, const Reference& reference,
             const Factors& factors, double psi1,
             const std::array<std::span<const double>, 3>& position,
             const std::array<std::span<const double>, 3>& momentum) {
    const double x_norm = psi1 + box, p_norm = factors.scale * psi1;
    require(positive_finite(x_norm) && positive_finite(p_norm),
            label + ": invalid displacement or momentum normalization");
    const std::size_t count = n * n * n;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        require(position[axis].size() == count && momentum[axis].size() == count,
                label + ": particle count");
    }
    const double cell = box / double(n);
    double x_error = 0.0, p_error = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const Vector q{double(i / (n * n)) * cell, double(i / n % n) * cell,
                       double(i % n) * cell};
        const auto shapes = reference.at(q);
        for (std::size_t axis = 0; axis < 3; ++axis) {
            std::array<double, 2> x{};
            double p = 0.0;
            for (std::size_t shape = 0; shape < 2; ++shape) {
                x[shape] = factors.x[shape] * shapes[shape][axis];
                p += factors.p[shape] * shapes[shape][axis];
            }
            const double observed = position[axis][i];
            if (!(observed >= 0.0 && observed < box)) {
                throw std::runtime_error(label + ": stored position outside box at particle="
                    + std::to_string(i) + " axis=" + std::to_string(axis));
            }
            const double dx = std::abs(periodic_residual(observed, q[axis], box, x));
            const double dp = std::abs(momentum[axis][i] - p);
            // std::max would silently discard a NaN after the current maximum.
            if (!std::isfinite(dx) || !std::isfinite(dp)) {
                throw std::runtime_error(label + ": nonfinite direct-sum comparison at particle="
                    + std::to_string(i) + " axis=" + std::to_string(axis));
            }
            x_error = std::max(x_error, dx);
            p_error = std::max(p_error, dp);
        }
    }
    x_error /= x_norm;
    p_error /= p_norm;
    std::cout << label << " x_error=" << x_error << " p_error=" << p_error << '\n';
    // Regression thresholds for these fixtures (about 45 and 180 binary64
    // epsilons), not a general rounding bound of the M^3 transforms and
    // (2K+1)^3 sums. Positions are compared on the scale L + rms(psi1),
    // momenta on a^2 H rms(psi1).
    require(x_error < 1e-14 && p_error < 4e-14, label + ": differs from the direct sums");
}

std::string label_of(std::size_t n, std::size_t k, std::size_t m, int order) {
    return "N=" + std::to_string(n) + " K=" + std::to_string(k) + " M=" + std::to_string(m)
        + " order=" + std::to_string(order);
}

// The LPT operator on the generated field, raised so that the second order is
// as large as the first, then multiplied by `amplitude`.
void check_operator(std::size_t n, std::size_t k, std::size_t m, int order, bool disk = false,
                    double amplitude = 1.0) {
    const auto config = load(n, k, m, order, disk);
    const std::string label = "operator " + label_of(n, k, m, order) + (disk ? " disk" : "")
        + (amplitude != 1.0 ? " tiny" : "");
    const cosmology::CosmologyModel cosmo(config.get_cosmology());
    const double box = config.get_box().L;
    const ic::LinearPowerSpectrum pk(config);
    const mesh::MeshGeometry geometry(box, m);
    mesh::ComplexField field(geometry.complex_size());
    ic::RandomField::generate(config, pk, geometry, field.data());

    // psi2 grows as the square of the amplitude: raise it by psi1/psi2.
    {
        const auto amplitudes =
            rms(Reference(linear_modes(field, geometry, int(k)), box), box);
        require(positive_finite(amplitudes[0]) && positive_finite(amplitudes[1]),
                label + ": invalid unscaled reference amplitudes");
        const double boost = amplitudes[0] / amplitudes[1];
        require(positive_finite(boost), label + ": invalid reference boost");
        for (auto& value : field) value *= boost;
    }
    // Take the rms before the amplitude: a tiny one would underflow its squares.
    const auto amplitudes = rms(Reference(linear_modes(field, geometry, int(k)), box), box);
    require(positive_finite(amplitudes[0]), label + ": invalid linear reference amplitude");
    if (order == 2) {
        const double balance = amplitudes[1] / amplitudes[0];
        require(balance >= 0.5 && balance <= 2.0,
                label + ": unbalanced reference amplitudes after the boost");
    }
    for (auto& value : field) value *= amplitude;
    const Reference reference(linear_modes(field, geometry, int(k)), box);
    const Factors factors = start_factors(config, cosmo, label);

    const std::size_t count = n * n * n;
    std::array<std::vector<double>, 6> state;
    for (auto& column : state) column.assign(count, 0.0);
    const double cell = box / double(n);
    for (std::size_t i = 0; i < count; ++i) {
        state[0][i] = double(i / (n * n)) * cell;
        state[1][i] = double(i / n % n) * cell;
        state[2][i] = double(i % n) * cell;
    }
    const auto& memory = config.get_memory_policy();
    mesh::FFTBackend fft(geometry, memory.ic_scratch_mode, memory.scratch_directory);
    ic::LPTDisplacement::apply_to_arrays(config, cosmo, fft, field,
        {std::span<double>(state[0]), std::span<double>(state[1]), std::span<double>(state[2])},
        {std::span<double>(state[3]), std::span<double>(state[4]), std::span<double>(state[5])});
    compare(label, n, box, reference, factors, amplitude * amplitudes[0],
            {std::span<const double>(state[0]), std::span<const double>(state[1]),
             std::span<const double>(state[2])},
            {std::span<const double>(state[3]), std::span<const double>(state[4]),
             std::span<const double>(state[5])});
}

// The production generator at the configured amplitude: lattice, field,
// displacement, wrapping and particle order.
void check_generate(std::size_t n, std::size_t k, std::size_t m, int order) {
    const auto config = load(n, k, m, order);
    const std::string label = "generate " + label_of(n, k, m, order);
    const cosmology::CosmologyModel cosmo(config.get_cosmology());
    const double box = config.get_box().L;
    core::ParticleStore particles;
    (void)ic::InitialConditions::generate(config, cosmo, particles);
    const std::size_t count = n * n * n;
    require(particles.num_owned_particles() == count, label + ": particle count");
    const auto ids = std::as_const(particles).get_ids();
    for (std::size_t i = 0; i < count; ++i) {
        require(ids[i] == i, label + ": particle identity is not the lattice index");
    }

    // The same field, drawn again: RandomField is a function of the mode.
    const ic::LinearPowerSpectrum pk(config);
    const mesh::MeshGeometry geometry(box, m);
    mesh::ComplexField field(geometry.complex_size());
    ic::RandomField::generate(config, pk, geometry, field.data());
    const Reference reference(linear_modes(field, geometry, int(k)), box);
    const auto amplitudes = rms(reference, box);
    if (order == 2) {
        // Below rounding, the second-order term would test nothing.
        require(amplitudes[1] > 1e6 * 1e-14 * (amplitudes[0] + box),
                label + ": second-order displacement too small to check");
    }
    const auto& store = std::as_const(particles);
    compare(label, n, box, reference, start_factors(config, cosmo, label), amplitudes[0],
            {store.get_positions_x(), store.get_positions_y(), store.get_positions_z()},
            {store.get_momenta_x(), store.get_momenta_y(), store.get_momenta_z()});
}
} // namespace

int main() try {
    // One host thread, so that the FFT planner's thread count
    // (omp_get_max_threads) does not depend on ambient settings; the FFTW
    // build and the CPU still matter.
    (void)hyowon::runtime::configure_host_threads(1);
    for (int order : {1, 2}) {
        // The generator requires M to be a multiple of N and, for 2LPT, M > 3K.
        for (std::size_t m : {16, 24}) check_operator(8, 3, m, order);
        check_operator(9, 4, 18, order);
        check_operator(8, 3, 16, order, true);
        // 3K < M <= 4K: the quadratic product aliases, its projection does not.
        check_operator(10, 3, 10, order);
        // At this amplitude the linear term is tiny and the quadratic one lies
        // far below the linear-relative tolerance (some of its products
        // underflow). The case checks the tiny momentum and finite, canonical
        // positions, not the second order.
        check_operator(8, 3, 16, order, false, 0x1p-520);
        check_generate(8, 3, 16, order);
        check_generate(9, 4, 18, order);
        check_generate(10, 3, 10, order);
    }
    std::cout << "PASS: lattice LPT against direct sums\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
