#pragma once

#include "hyowon/core/types.hpp"
#include "hyowon/mesh/fft_backend.hpp"
#include "hyowon/mesh/mesh_field.hpp"

#include <cstddef>
#include <memory>
#include <span>

namespace hyowon::mesh {

// r2c/c2r transforms of a mesh that all ranks of MPI_COMM_WORLD share in x
// slabs, with FFTW-MPI. Construction, destruction and the transforms are
// collective. The object owns the two arrays that its plans were made for.
class MpiFFTBackend {
public:
    explicit MpiFFTBackend(std::size_t grid_size);

    // The cells of this slab. A transform destroys them.
    std::span<core::Real> cells() noexcept { return {storage_.get(), cell_count_}; }
    // The modes of this slab. FFTW may need more elements than these.
    ComplexField& modes() noexcept { return modes_; }

    // Unnormalized transform of cells() into modes().
    void forward();
    // Transform with the factor 1/N^3. Overwrites `modes`, a mesh of the size of
    // modes(). `out` is cells() or an array apart from it.
    void inverse(ComplexField& modes, std::span<core::Real> out);

private:
    struct Free {
        void operator()(core::Real* data) const noexcept { fftw_free(data); }
    };

    std::size_t n_;
    // FFTW pads the last dimension of the real array to this length.
    std::size_t padded_row_;
    std::size_t cell_count_{0};
    core::Real norm_factor_;
    std::unique_ptr<core::Real, Free> storage_;
    ComplexField modes_{0};
    FftwPlan forward_;
    FftwPlan inverse_;
};

} // namespace hyowon::mesh
