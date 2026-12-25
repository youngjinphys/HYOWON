#include "hyowon/ic/lpt_displacement.hpp"
#include "hyowon/ic/particle_lattice_bandlimit.hpp"
#include "hyowon/math/periodic_box.hpp"
#include "hyowon/runtime/raw_scratch_buffer.hpp"
#include "hyowon/runtime/real_scratch_buffer.hpp"
#include "hyowon/runtime/thread_policy.hpp"

#include <complex>
#include <memory>

namespace hyowon {
namespace ic {

void LPTDisplacement::apply_to_arrays(
    const config::SimulationParameters& config,
    const cosmology::CosmologyModel& cosmology,
    mesh::FFTBackend& fft,
    mesh::ComplexField& density_k_field,
    const std::array<std::span<core::Real>, 3>& position,
    const std::array<std::span<core::Real>, 3>& momentum) {
    using Complex = std::complex<core::Real>;
    const std::size_t N =
        static_cast<std::size_t>(config.get_box().N);
    const core::Real L = config.get_box().L;
    const mesh::MeshGeometry& geometry = fft.geometry();
    const std::size_t N_mesh = geometry.grid_size();
    const std::uint64_t max_mode = config.ic_effective_max_mode_per_axis();

    const core::Real a_start =
        1.0 / (1.0 + config.get_time().z_start);
    const core::Real D1 = cosmology.D1(a_start);
    const core::Real D2 = cosmology.D2(a_start);
    const core::Real f1 = cosmology.f1(a_start);
    const core::Real f2 = cosmology.f2(a_start);
    const core::Real H_start = cosmology.H(a_start);

    // Both orders displace by a factor times the transform of i k/k^2 F(k): F is
    // the density at first order and the source S of phi2(k) = -S/k^2 at second.
    const core::Real p_factor_1 =
        a_start * a_start * H_start * f1;
    const core::Real x_factor_2 = -D2 / (D1 * D1);
    const core::Real p_factor_2 =
        a_start * a_start * H_start * f2 * x_factor_2;
    // FFTW c2r destroys psi_k. Both work arrays follow the configured scratch mode.
    const auto& scratch_policy = config.get_memory_policy();
    runtime::RawScratchBuffer psi_k_storage(
        geometry.complex_size() * sizeof(Complex),
        scratch_policy.ic_scratch_mode, scratch_policy.scratch_directory,
        "lpt_psi_k", true);
    auto* const psi_k_data = static_cast<Complex*>(psi_k_storage.data());
    std::uninitialized_value_construct_n(psi_k_data, geometry.complex_size());
    mesh::ComplexField psi_k(
        psi_k_data, geometry.complex_size(), mesh::external_mesh_storage);
    runtime::RealScratchBuffer psi_real(
        geometry.real_size(), scratch_policy.ic_scratch_mode,
        scratch_policy.scratch_directory, "lpt_psi_real");
    const std::size_t sampling_ratio = N_mesh / N;

    // psi_real = transform of operation(F(k), k, k^2) over the generated modes.
    // They lie below the Nyquist planes, so an odd or mixed derivative needs no
    // special case. A second-order source is wider and is cut to them here.
    const auto transform = [&](const auto& operation) {
#ifdef HYOWON_HAS_OPENMP
        #pragma omp parallel for collapse(2) schedule(static) \
            if(runtime::should_use_host_parallel_team(N_mesh * N_mesh))
#endif
        for (std::size_t ix = 0; ix < N_mesh; ++ix) {
            for (std::size_t iy = 0; iy < N_mesh; ++iy) {
                const core::Real kx = geometry.k_component(ix);
                const core::Real ky = geometry.k_component(iy);
                for (std::size_t iz = 0; iz <= N_mesh / 2; ++iz) {
                    const std::size_t index = geometry.complex_index(ix, iy, iz);
                    if (!is_generated_mode(
                            geometry.mode_number(ix), geometry.mode_number(iy),
                            geometry.mode_number(iz), max_mode)) {
                        psi_k[index] = {0.0, 0.0};
                        continue;
                    }
                    const core::Real k[3] = {kx, ky, geometry.k_component(iz)};
                    const core::Real k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
                    psi_k[index] = operation(density_k_field[index], k, k2);
                }
            }
        }
        fft.inverse(psi_k, {psi_real.data(), psi_real.size()});
    };

    // A non-finite value reaches the particles, where
    // core::require_admitted_particles refuses it.
    const auto displace = [&](core::Real x_factor, core::Real p_factor) {
        for (std::size_t dim = 0; dim < 3; ++dim) {
            transform([dim](Complex value, const core::Real* k, core::Real k2) {
                const core::Real factor = k[dim] / k2;
                return Complex{-value.imag() * factor, value.real() * factor};
            });
            const auto x = position[dim];
            const auto p = momentum[dim];
#ifdef HYOWON_HAS_OPENMP
            #pragma omp parallel for collapse(3) schedule(static) \
                if(runtime::should_use_host_parallel_team(x.size()))
#endif
            for (std::size_t ix = 0; ix < N; ++ix) {
                for (std::size_t iy = 0; iy < N; ++iy) {
                    for (std::size_t iz = 0; iz < N; ++iz) {
                        const std::size_t particle_index =
                            (ix * N + iy) * N + iz;
                        const core::Real psi = psi_real[geometry.real_index(
                            ix * sampling_ratio,
                            iy * sampling_ratio,
                            iz * sampling_ratio)];
                        x[particle_index] = math::wrap(
                            x[particle_index] + x_factor * psi, L);
                        p[particle_index] += p_factor * psi;
                    }
                }
            }
        }
    };

    displace(1.0, p_factor_1);
    if (config.get_ic().lpt_order != 2) return;

    {
        runtime::RealScratchBuffer source_r(
            geometry.real_size(),
            config.get_memory_policy().ic_scratch_mode,
            config.get_memory_policy().scratch_directory,
            "2lpt_source_r");
        // The scratch storage is uninitialized: the first term assigns.
        const auto add_square = [&](core::Real weight, bool first = false) {
#ifdef HYOWON_HAS_OPENMP
            #pragma omp parallel for schedule(static) \
                if(runtime::should_use_host_parallel_team(source_r.size()))
#endif
            for (std::size_t index = 0; index < source_r.size(); ++index) {
                const core::Real term =
                    weight * psi_real[index] * psi_real[index];
                source_r[index] = first ? term : source_r[index] + term;
            }
        };
        const auto hessian = [&](int a, int b) {
            transform([a, b](Complex value, const core::Real* k, core::Real k2) {
                return value * (k[a] * k[b] / k2);
            });
        };

        // The diagonal contribution is the second elementary invariant of H:
        //   Hxx*Hyy + Hxx*Hzz + Hyy*Hzz
        //     = 0.5 * ((tr H)^2 - Hxx^2 - Hyy^2 - Hzz^2).
        // In exact arithmetic tr H(k) = delta(k) for each retained mode,
        // since sum_i k_i^2/k^2 = 1. One density transform represents tr H,
        // without storing the sum of the diagonal terms.
        for (int dim = 0; dim < 3; ++dim) {
            hessian(dim, dim);
            add_square(-0.5, dim == 0);
        }
        constexpr int cross_pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
        for (const auto& pair : cross_pairs) {
            hessian(pair[0], pair[1]);
            add_square(-1.0);
        }
        // tr H
        transform([](Complex value, const core::Real*, core::Real) {
            return value;
        });
        add_square(0.5);

        // The density spectrum is no longer needed; its storage now holds the
        // 2LPT source.
        fft.forward({source_r.data(), source_r.size()}, density_k_field);
    }
    displace(x_factor_2, p_factor_2);
}

} // namespace ic
} // namespace hyowon
