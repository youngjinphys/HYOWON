#include "hyowon/analysis/filament_statistics.hpp"
#include "tidal_tensor_inertia.hpp"

#include "hyowon/analysis/fourier_density_field.hpp"
#include "hyowon/mesh/fft_backend.hpp"
#include "hyowon/mesh/fourier_hessian.hpp"
#include "hyowon/mesh/mesh_field.hpp"
#include "hyowon/mesh/mesh_geometry.hpp"

#include <cmath>
#include <cstddef>
#include <numbers>
#include <utility>
#include <vector>

namespace hyowon {
namespace analysis {

using core::Real;

TidalWebSummary classify_tidal_web(
    core::Real box_size,
    const core::ParticleStore& particles,
    const TidalWebOptions& options) {
    const std::size_t n = static_cast<std::size_t>(options.mesh_size);
    const Real L = box_size;
    const mesh::MeshGeometry geometry(L, n);
    const long double smoothing_ratio =
        static_cast<long double>(options.gaussian_smoothing_radius) / L;
    const std::size_t cells = geometry.real_size();
    mesh::FFTBackend fft(geometry);
    FourierDensityField field = FourierDensityBuilder::build(
        particles, false, fft);

    mesh::ComplexField modes(geometry.complex_size());
    // xx, xy, xz, yy, yz, zz
    std::vector<mesh::RealField> tensor;
    tensor.reserve(6);
    for (int a = 0; a < 3; ++a) {
        for (int b = a; b < 3; ++b) {
#ifdef HYOWON_HAS_OPENMP
            #pragma omp parallel for schedule(static)
#endif
            for (std::size_t ix = 0; ix < n; ++ix) {
                for (std::size_t iy = 0; iy < n; ++iy) {
                    for (std::size_t iz = 0; iz <= n / 2; ++iz) {
                        const std::size_t index =
                            geometry.complex_index(ix, iy, iz);
                        const auto mx = geometry.mode_number(ix);
                        const auto my = geometry.mode_number(iy);
                        const auto mz = geometry.mode_number(iz);
                        const Real components[3]{
                            static_cast<Real>(mx),
                            static_cast<Real>(my),
                            static_cast<Real>(mz)};
                        const Real m2 = components[0] * components[0]
                            + components[1] * components[1]
                            + components[2] * components[2];
                        if (m2 == 0.0) {
                            modes[index] = {0.0, 0.0};
                            continue;
                        }
                        const bool nyquist[3]{
                            2 * ix == n, 2 * iy == n, 2 * iz == n};
                        // kR is dimensionless. Forming k first could overflow
                        // although the Gaussian is finite (including R=0).
                        const long double kr = 2.0L * std::numbers::pi_v<long double>
                            * std::sqrt(static_cast<long double>(m2))
                            * smoothing_ratio;
                        const Real kernel = mesh::real_fourier_hessian_numerator(
                                a, b, components, nyquist) / m2
                            * static_cast<Real>(std::exp(-0.5L * kr * kr));
                        // field.modes is DFT[delta]/N^3 and the inverse applies
                        // another 1/N^3; the tensor is the plain sum over k.
                        modes[index] = field.modes[index]
                            * (static_cast<Real>(cells) * kernel);
                    }
                }
            }
            // The last component has read the density for the last time.
            if (tensor.size() == 5) field.modes = mesh::ComplexField(0);
            mesh::RealField component(cells);
            fft.inverse(modes, component);
            tensor.push_back(std::move(component));
        }
    }

    // Cells by their number of eigenvalues above the threshold.
    std::size_t count[4]{};
#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel for schedule(static) reduction(+:count[:4])
#endif
    for (std::size_t i = 0; i < cells; ++i) {
        ++count[detail::tidal_tensor_positive_count(
            tensor[0][i], tensor[1][i], tensor[2][i],
            tensor[3][i], tensor[4][i], tensor[5][i], options.lambda_threshold)];
    }
    const auto fraction = [cells](std::size_t members) {
        return static_cast<Real>(members) / static_cast<Real>(cells);
    };
    return {fraction(count[0]), fraction(count[1]),
            fraction(count[2]), fraction(count[3])};
}

} // namespace analysis
} // namespace hyowon
