// Periodic Poisson kernels selected by PMForceMethod.
// k=0 is zero; 4*pi*G normalization is applied here.
#pragma once

#include "hyowon/core/types.hpp"
#include "hyowon/mesh/mesh_geometry.hpp"
#include "hyowon/mesh/mesh_field.hpp"
#include "hyowon/mesh/pm_force_method.hpp"

#include <vector>

namespace hyowon {
namespace mesh {

class GreenFunction {
public:
    GreenFunction(const MeshGeometry& geom, PMForceMethod method);

    // In-place delta_rho(k) -> phi(k), on a field of geom.complex_size() modes.
    void apply(ComplexField& field_k) const noexcept;

private:
    MeshGeometry geom_;
    PMForceMethod method_;
    std::vector<core::Real> laplacian_symbol_1d_;
    std::vector<core::Real> assignment_window_1d_;

    core::Real evaluate_kernel(std::size_t ix, std::size_t iy, std::size_t iz) const noexcept;
};

} // namespace mesh
} // namespace hyowon
