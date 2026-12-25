#pragma once

#include "hyowon/core/particle_store.hpp"
#include "hyowon/core/types.hpp"

#include <cstddef>
#include <span>
#include <string_view>

namespace hyowon {
namespace analysis {

// The reduced tensor measures radii in units of the axes of its metric, so rounding
// errors grow as a/c. Below this limit the metric counts as flat. Three members about
// their center of mass lie in a plane, and rounding alone gives them a thickness.
inline constexpr core::Real minimum_reduced_c_over_a = 1e-9;

struct HaloShapeOptions {
    // max_iterations and convergence_tolerance must be positive.
    bool use_reduced_tensor{false};
    int max_iterations{0};
    core::Real convergence_tolerance{0.0};
};

struct HaloShapeResult {
    // The signs of the axes are arbitrary.
    core::Vec3 major_axis{0.0, 0.0, 0.0};
    core::Vec3 intermediate_axis{0.0, 0.0, 0.0};
    core::Vec3 minor_axis{0.0, 0.0, 0.0};

    core::Real axis_ratio_b_over_a{0.0};
    core::Real axis_ratio_c_over_a{0.0};
    // Defined only for a computed shape with reported c/a != 1; use the flag.
    core::Real triaxiality{0.0};
    std::size_t particle_count{0};
    std::size_t directional_particle_count{0};
    bool converged{false};
    int iterations{0};
    // computed_converged, computed_not_converged, or why there is no shape.
    std::string_view status{"insufficient_particles"};

    bool computed() const noexcept { return status.starts_with("computed"); }
    bool triaxiality_defined() const noexcept {
        return computed() && axis_ratio_c_over_a != 1.0;
    }
};

class HaloShapeAnalyzer {
public:
    // The members are distinct owned particles in ascending order of ID. The
    // center and box_size are finite, box_size and the options are positive.
    static HaloShapeResult compute(
        const core::ParticleStore& particles,
        core::Vec3 center,
        core::Real box_size,
        std::span<const std::size_t> member_indices,
        const HaloShapeOptions& options);
};

} // namespace analysis
} // namespace hyowon
