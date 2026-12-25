#pragma once

#include "hyowon/core/types.hpp"
#include "hyowon/math/periodic_box.hpp"
#include "hyowon/mesh/mesh_field.hpp"
#include "hyowon/mesh/mesh_geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace hyowon::mesh::detail {

struct CICCoordinate1D {
    std::int64_t base{0};
    core::Real fraction{0.0};
};

inline constexpr std::array<core::Real, 2> cic_gather_axis_weights(
    core::Real fraction) noexcept {
    return {1.0 - fraction, fraction};
}

// Base cell of a finite periodic coordinate and the position in that cell.
class CICCoordinateAxis {
public:
    explicit CICCoordinateAxis(const MeshGeometry& geometry)
        : box_size_(geometry.box_size()),
          cell_size_(geometry.cell_size()),
          upper_(std::nextafter(
              static_cast<core::Real>(geometry.grid_size()), 0.0)) {}

    CICCoordinate1D operator()(core::Real position) const noexcept {
        // The quotient can round up to the mesh size.
        const core::Real scaled =
            std::min(math::wrap(position, box_size_) / cell_size_, upper_);
        const core::Real base = std::floor(scaled);
        return {static_cast<std::int64_t>(base), scaled - base};
    }

private:
    core::Real box_size_;
    core::Real cell_size_;
    core::Real upper_;
};

// The mesh values at the eight nodes around a position, and the CIC weights
// of the two nodes on each axis.
struct CICStencil {
    std::array<std::array<core::Real, 2>, 3> weight;
    core::Real value[2][2][2];
};

// `right_ghost` is the plane after a slab; a full mesh does not need it.
inline CICStencil gather_cic_stencil(
    const MeshGeometry& geometry,
    const CICCoordinateAxis& axis,
    const RealField& field,
    const RealField* right_ghost,
    core::Real x,
    core::Real y,
    core::Real z) {
    const std::array<CICCoordinate1D, 3> cell{axis(x), axis(y), axis(z)};
    CICStencil stencil;
    for (std::size_t dim = 0; dim < 3; ++dim) {
        stencil.weight[dim] = cic_gather_axis_weights(cell[dim].fraction);
    }
    const std::size_t begin = geometry.local_0_start();
    for (int ox = 0; ox < 2; ++ox) {
        const std::size_t gx = geometry.wrap_index(cell[0].base + ox);
        const bool local = gx >= begin && gx < begin + geometry.local_n0();
        const core::Real* const plane = local
            ? field.data() + geometry.real_index(gx - begin, 0, 0)
            : right_ghost->data();
        for (int oy = 0; oy < 2; ++oy) {
            const core::Real* const row = plane
                + geometry.wrap_index(cell[1].base + oy) * geometry.grid_size();
            for (int oz = 0; oz < 2; ++oz) {
                stencil.value[ox][oy][oz] =
                    row[geometry.wrap_index(cell[2].base + oz)];
            }
        }
    }
    return stencil;
}

} // namespace hyowon::mesh::detail
