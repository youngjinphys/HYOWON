// FFTW planning, and the r2c/c2r transforms of a whole N^3 mesh in one process.
// FFTW's planner is not thread-safe: only the main thread, outside parallel
// regions, makes and destroys plans.
#pragma once

#include "hyowon/config/memory_policy.hpp"
#include "hyowon/mesh/mesh_field.hpp"
#include "hyowon/mesh/mesh_geometry.hpp"

#include <fftw3.h>

#include <memory>
#include <span>
#include <string>
#include <type_traits>

namespace hyowon::mesh {

struct DestroyFftwPlan {
    void operator()(fftw_plan plan) const noexcept { fftw_destroy_plan(plan); }
};
using FftwPlan = std::unique_ptr<std::remove_pointer_t<fftw_plan>, DestroyFftwPlan>;

inline fftw_complex* fftw_modes(ComplexField& modes) noexcept {
    return reinterpret_cast<fftw_complex*>(modes.data());
}

// Lets the following plans use the current number of OpenMP threads, which it
// returns, and makes FFTW forget its wisdom, so that no plan depends on an
// earlier one.
int prepare_fftw_planner();

// Hash of the files that hold the FFTW functions in use. A statically linked
// FFTW is identified by the executable.
std::string fftw_libraries_sha256();

class FFTBackend {
public:
    // The scratch mode places the arrays used to construct the FFTW plans.
    explicit FFTBackend(
        const MeshGeometry& geometry,
        config::ScratchMode scratch_mode = config::ScratchMode::Memory,
        const std::string& scratch_directory = {});

    const MeshGeometry& geometry() const noexcept { return geometry_; }

    // Unnormalized. The arrays hold the whole mesh and are aligned as by malloc,
    // like those of the plans.
    void forward(std::span<core::Real> in, ComplexField& out) const;
    // With the factor 1/N^3. Overwrites the modes.
    void inverse(ComplexField& in, std::span<core::Real> out) const;

private:
    MeshGeometry geometry_;
    core::Real norm_factor_;
    FftwPlan forward_;
    FftwPlan inverse_;
};

} // namespace hyowon::mesh
