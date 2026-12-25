#include "hyowon/ic/random_field.hpp"

#include "hyowon/core/loop_failure.hpp"
#include "hyowon/ic/particle_lattice_bandlimit.hpp"
#include "hyowon/ic/philox_rng.hpp"
#include "hyowon/runtime/thread_policy.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>
#include <type_traits>

namespace hyowon {
namespace ic {

void RandomField::generate(
    const config::SimulationParameters& config,
    const LinearPowerSpectrum& pk,
    const mesh::MeshGeometry& geometry,
    std::complex<core::Real>* data) {
    static_assert(
        std::is_trivially_destructible_v<std::complex<core::Real>>,
        "Existing elements are replaced without destruction");
    const std::size_t n = geometry.grid_size();
    const core::Real k_factor = 2.0 * std::numbers::pi / geometry.box_size();
    const std::uint64_t seed = config.get_ic().seed;
    const bool fixed_amplitude = config.get_ic().amplitude_mode == "fixed";
    const bool reverse_pair = config.get_ic().phase_pairing == "pair_b";
    const std::uint64_t max_mode = config.ic_effective_max_mode_per_axis();

    const long double N = static_cast<long double>(n);
    const long double L = geometry.box_size();
    const long double variance_factor = N * N * N * N * N * N / L / L / L;

    const auto draw = [&](std::int64_t kx, std::int64_t ky, std::int64_t kz) {
        const core::Real power = pk.evaluate(
            represented_mode_wavenumber(kx, ky, kz, k_factor));
        const auto variance = static_cast<core::Real>(variance_factor * power);
        const core::Real sigma = std::sqrt(
            fixed_amplitude ? variance : variance / 2.0);

        // The retained band lies below the Nyquist planes, so only kz = 0 stores
        // both members of a Hermitian pair. The one whose leading non-zero
        // component is negative is the conjugate of the other one's draw.
        const bool conjugate = kz == 0 && (kx < 0 || (kx == 0 && ky < 0));
        const auto counter_x = static_cast<std::int32_t>(conjugate ? -kx : kx);
        const auto counter_y = static_cast<std::int32_t>(conjugate ? -ky : ky);
        const auto counter_z = static_cast<std::int32_t>(kz);
        core::Real real = 0.0;
        core::Real imag = 0.0;
        if (fixed_amplitude) {
            const core::Real phase = 2.0 * std::numbers::pi
                * rng::uniform_pair_open01(
                    seed, counter_x, counter_y, counter_z,
                    rng::STREAM_FIXED_PHASE).first;
            real = sigma * std::cos(phase);
            imag = sigma * std::sin(phase);
        } else {
            const auto [n1, n2] = rng::normal_pair(
                seed, counter_x, counter_y, counter_z,
                rng::STREAM_GAUSSIAN_FOURIER);
            real = sigma * n1;
            imag = sigma * n2;
        }
        if (conjugate) imag = -imag;
        const std::complex<core::Real> mode{real, imag};
        return reverse_pair ? -mode : mode;
    };

    core::LoopFailure failure;
#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel for schedule(static) \
        if(runtime::should_use_host_parallel_team(n * n))
#endif
    for (std::size_t i = 0; i < n; ++i) {
        failure.run(i, [&] {
            const std::int64_t kx = geometry.mode_number(i);
            for (std::size_t j = 0; j < n; ++j) {
                const std::int64_t ky = geometry.mode_number(j);
                for (std::size_t k = 0; k <= n / 2; ++k) {
                    const std::int64_t kz = geometry.mode_number(k);
                    std::construct_at(
                        data + geometry.complex_index(i, j, k),
                        is_generated_mode(kx, ky, kz, max_mode)
                            ? draw(kx, ky, kz) : std::complex<core::Real>{});
                }
            }
        });
    }
    failure.rethrow();
}

} // namespace ic
} // namespace hyowon
