// A generated mode exactly at the last tabulated wavenumber. The generator and
// the evidence pass must evaluate the spectrum at the same wavenumber, or the
// evidence pass can refuse such a mode as outside the table.
//
// Arguments: a generated-IC configuration and tests/fixtures/
// ic_spectrum_endpoint.dat, whose last k is the corner mode (1,1,1) of a
// 13 Mpc/h box. With N=4 the generated band is {-1,0,1}^3 minus the zero
// mode: 26 modes, all inside the one evidence shell 1 <= |n| < 2. The third
// argument is tests/fixtures/ic_spectrum_overshoot.dat, whose spline rises far
// above its rows.
#include "hyowon/config/config_loader.hpp"
#include "hyowon/core/particle_store.hpp"
#include "hyowon/cosmology/cosmology_model.hpp"
#include "hyowon/ic/initial_conditions.hpp"
#include "hyowon/ic/linear_power_spectrum.hpp"
#include "hyowon/ic/particle_lattice_bandlimit.hpp"
#include "hyowon/ic/random_field.hpp"
#include "hyowon/ic/realised_ic_evidence.hpp"
#include "hyowon/mesh/mesh_field.hpp"
#include "hyowon/mesh/mesh_geometry.hpp"
#include "hyowon/runtime/thread_policy.hpp"

#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
} // namespace

int main(int argc, char** argv) try {
    using namespace hyowon;
    if (argc != 4) {
        std::cerr << "usage: test_ic_spectrum_endpoint <config.toml> <endpoint.dat> "
                     "<overshoot.dat>\n";
        return 2;
    }
    std::vector<std::string> overrides{
        "box.comoving_size_Mpc_h=13",
        "box.particles_per_dimension=4",
        "box.pm_mesh_per_dimension=8",
        "ic.mesh_per_dimension=8",
        "ic.power_spectrum_file=" + std::string(argv[2]),
        "ic.amplitude_mode=fixed"};
    // One host thread, so that the FFT planner's thread count does not depend
    // on ambient settings (the FFTW build and the CPU still matter).
    (void)runtime::configure_host_threads(1);
    const auto config = config::ConfigLoader::load_with_identity(argv[1], overrides);
    require(config.get_box().N == 4 && config.ic_mesh_per_dimension() == 8
                && config.ic_effective_max_mode_per_axis() == 1,
            "unexpected test configuration");
    const ic::LinearPowerSpectrum power(config);

    // The fixture must put the corner mode exactly on its last row; otherwise
    // this test no longer reaches the endpoint.
    constexpr double last = 0x1.ac9d5fbc83e99p-1;  // 0.83713816810810038
    const double k_fundamental = 2.0 * std::numbers::pi / config.get_box().L;
    require(ic::represented_mode_wavenumber(1, 1, 1, k_fundamental) == last
                && power.normalization_diagnostics().support_k_max_h_Mpc == last,
            "the corner mode is not the last tabulated wavenumber");
    bool refused = false;
    try {
        (void)power.evaluate(std::nextafter(last, std::numeric_limits<double>::infinity()));
    } catch (const std::out_of_range&) {
        refused = true;
    }
    require(refused, "accepted a query beyond the spectrum table");

    // The evidence of the generated field, as InitialConditions::generate
    // computes it.
    const std::size_t mesh = config.ic_mesh_per_dimension();
    const mesh::MeshGeometry geometry(config.get_box().L, mesh);
    mesh::ComplexField field(geometry.complex_size());
    ic::RandomField::generate(config, power, geometry, field.data());
    const auto evidence =
        ic::summarize_generated_fourier_realisation(config, power, field);

    // The shell holds the 6 axial, 12 face-diagonal and 8 corner modes. A
    // fixed amplitude gives every mode |delta_k|^2 = M^6 P / L^3, so the
    // realised power of the shell is the mean of P over them.
    const double k_mean = k_fundamental
        * (6.0 + 12.0 * std::numbers::sqrt2 + 8.0 * std::numbers::sqrt3) / 26.0;
    const double target = (6.0 * power.evaluate(k_fundamental)
        + 12.0 * power.evaluate(std::numbers::sqrt2 * k_fundamental)
        + 8.0 * power.evaluate(last)) / 26.0;
    // An empirical regression value for the rounding, not a proven bound.
    constexpr double tolerance = 8.0 * std::numeric_limits<double>::epsilon();
    const auto near = [](double value, double reference) {
        return std::abs(value / reference - 1.0) <= tolerance;
    };
    require(evidence.bins.size() == 1, "expected one evidence shell");
    const auto& bin = evidence.bins[0];
    std::cout << std::setprecision(17) << "modes=" << bin.mode_count
              << " k_mean/expected-1=" << bin.k_mean / k_mean - 1.0
              << " target/expected-1=" << bin.target_power / target - 1.0
              << " realised/expected-1=" << bin.realised_power / target - 1.0
              << " ratio-1=" << bin.realised_to_target_ratio - 1.0 << '\n';
    require(bin.mode_count == 26, "expected the 26 modes of the shell");
    require(near(bin.k_mean, k_mean), "the mean wavenumber of the shell is wrong");
    require(near(bin.target_power, target) && near(bin.realised_power, target)
                && near(bin.realised_to_target_ratio, 1.0),
            "fixed-realisation evidence does not hold the target power in its 26 modes");

    // The production path, evidence included, completes for the same mode.
    const cosmology::CosmologyModel cosmo(config.get_cosmology());
    core::ParticleStore particles;
    (void)ic::InitialConditions::generate(config, cosmo, particles);
    require(particles.num_owned_particles() == 64, "generated particle count");

    // Generated speeds have the limit of those in a snapshot.
    overrides[4] = "ic.power_spectrum_file=" + std::string(argv[3]);
    std::string refusal;
    try {
        (void)ic::InitialConditions::generate(
            config::ConfigLoader::load_with_identity(argv[1], overrides), cosmo, particles);
    } catch (const std::runtime_error& error) {
        refusal = error.what();
    }
    require(refusal.starts_with("Generated velocities"), "accepted absurd speeds: " + refusal);
    std::cout << "PASS: IC spectrum endpoint\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
