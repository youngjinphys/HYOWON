#pragma once

#include "hyowon/core/types.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>

namespace hyowon {
namespace mesh {

// A periodic cubic mesh, or the slab of its x planes from local_0_start on that a
// rank holds. alloc_local is the number of complex values that FFTW wants for it.
class MeshGeometry {
public:
    MeshGeometry(core::Real box_size, std::size_t n_mesh)
        : MeshGeometry(box_size, n_mesh, n_mesh, 0, 0) {}

    MeshGeometry(core::Real box_size,
                 std::size_t n_mesh,
                 std::size_t local_n0,
                 std::size_t local_0_start,
                 std::size_t alloc_local)
        : L_(box_size),
          N_(n_mesh),
          dx_(box_size / static_cast<core::Real>(n_mesh)),
          local_n0_(local_n0),
          local_0_start_(local_0_start) {
        // The bytes of local_n0 * N * N complex numbers must fit size_t.
        if (N_ > std::numeric_limits<std::size_t>::max()
                / (2 * sizeof(core::Real)) / N_ / local_n0_) {
            throw std::length_error(
                "A mesh of " + std::to_string(N_) + " cells per dimension is too large");
        }
        real_size_ = local_n0_ * N_ * N_;
        complex_size_ = std::max(alloc_local, local_n0_ * N_ * (N_ / 2 + 1));
    }

    core::Real box_size() const noexcept { return L_; }
    std::size_t grid_size() const noexcept { return N_; }
    core::Real cell_size() const noexcept { return dx_; }

    std::size_t local_n0() const noexcept { return local_n0_; }
    std::size_t local_0_start() const noexcept { return local_0_start_; }

    std::size_t real_size() const noexcept { return real_size_; }

    std::size_t real_index(std::size_t local_ix,
                           std::size_t iy,
                           std::size_t iz) const noexcept {
        assert(local_ix < local_n0_ && iy < N_ && iz < N_);
        return (local_ix * N_ + iy) * N_ + iz;
    }

    std::size_t wrap_index(std::int64_t index) const noexcept {
        const std::int64_t n = static_cast<std::int64_t>(N_);
        std::int64_t wrapped = index % n;
        if (wrapped < 0) wrapped += n;
        return static_cast<std::size_t>(wrapped);
    }

    std::size_t complex_size() const noexcept { return complex_size_; }

    std::size_t complex_index(std::size_t local_ix,
                              std::size_t iy,
                              std::size_t iz) const noexcept {
        const std::size_t nz_complex = N_ / 2 + 1;
        assert(local_ix < local_n0_ && iy < N_ && iz < nz_complex);
        return iz + nz_complex * (iy + N_ * local_ix);
    }

    std::size_t global_ix(std::size_t local_ix) const noexcept {
        assert(local_ix < local_n0_);
        return local_0_start_ + local_ix;
    }

    std::int64_t mode_number(std::size_t index) const noexcept {
        assert(index < N_);
        const std::int64_t signed_index = static_cast<std::int64_t>(index);
        const std::int64_t half = static_cast<std::int64_t>(N_ / 2);
        return signed_index <= half
            ? signed_index
            : signed_index - static_cast<std::int64_t>(N_);
    }

    core::Real k_component(std::size_t index) const noexcept {
        return 2.0 * std::numbers::pi
            * static_cast<core::Real>(mode_number(index)) / L_;
    }

    core::Real k_mag2(std::size_t ix,
                      std::size_t iy,
                      std::size_t iz) const noexcept {
        const core::Real kx = k_component(ix);
        const core::Real ky = k_component(iy);
        const core::Real kz = k_component(iz);
        return kx * kx + ky * ky + kz * kz;
    }

private:
    core::Real L_;
    std::size_t N_;
    core::Real dx_;
    std::size_t local_n0_;
    std::size_t local_0_start_;
    std::size_t real_size_;
    std::size_t complex_size_;
};

} // namespace mesh
} // namespace hyowon
