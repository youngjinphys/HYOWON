#include "hyowon/ic/realised_ic_checks.hpp"
#include "hyowon/math/deterministic_sum.hpp"
#include "hyowon/math/periodic_box.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace hyowon {
namespace ic {

namespace {

// Compensated sum of squares.
struct SumOfSquares {
    math::CompensatedSum sum;

    void add(core::Real value) noexcept {
        const long double wide = value;
        sum.add(wide * wide);
    }
    void merge(const SumOfSquares& other) noexcept { sum.add(other.sum); }
    long double root_mean_square(std::size_t count) const noexcept {
        return std::sqrt(sum.value() / static_cast<long double>(count));
    }
};

struct StructuralAccumulator {
    SumOfSquares displacement;
    SumOfSquares momentum;
    long double displacement_max{0.0L};
    long double momentum_max{0.0L};
    long double determinant_min{std::numeric_limits<long double>::infinity()};
    long double determinant_max{-std::numeric_limits<long double>::infinity()};
    std::size_t determinant_evaluated_count{0};
    std::size_t determinant_unevaluable_count{0};
    std::size_t determinant_nonpositive_count{0};

    void merge(const StructuralAccumulator& other) noexcept {
        displacement.merge(other.displacement);
        momentum.merge(other.momentum);
        displacement_max = std::max(displacement_max, other.displacement_max);
        momentum_max = std::max(momentum_max, other.momentum_max);
        determinant_min = std::min(determinant_min, other.determinant_min);
        determinant_max = std::max(determinant_max, other.determinant_max);
        determinant_evaluated_count += other.determinant_evaluated_count;
        determinant_unevaluable_count += other.determinant_unevaluable_count;
        determinant_nonpositive_count += other.determinant_nonpositive_count;
    }
};

} // namespace

RealisedICSummary summarize_realised_lattice_ic(
    std::size_t particles_per_dimension,
    core::Real box_size_Mpc_h,
    const std::array<std::span<core::Real>, 3>& position,
    const std::array<std::span<core::Real>, 3>& momentum) {
    const std::size_t n = particles_per_dimension;
    const std::size_t particle_count = n * n * n;
    const core::Real spacing = box_size_Mpc_h / static_cast<core::Real>(n);
    const long double inverse_spacing = 1.0L
        / static_cast<long double>(spacing);
    // Fixed blocks make the merge order independent of the OpenMP team.
    constexpr std::size_t block_size = 1U << 18U;
    const std::size_t block_count = (particle_count - 1U) / block_size + 1U;
    std::vector<StructuralAccumulator> blocks(block_count);
#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel for schedule(static) if(block_count >= 2)
#endif
    for (std::size_t block = 0; block < block_count; ++block) {
        auto& accumulator = blocks[block];
        const std::size_t begin = block * block_size;
        const std::size_t end =
            begin + std::min(block_size, particle_count - begin);
        for (std::size_t index = begin; index < end; ++index) {
            const std::size_t cell[3] = {index / (n * n), index / n % n, index % n};
            core::Real x[3];
            core::Real p[3];
            for (int axis = 0; axis < 3; ++axis) {
                x[axis] = position[axis][index];
                p[axis] = momentum[axis][index];
            }

            long double displacement[3];
            for (int axis = 0; axis < 3; ++axis) {
                const core::Real component = math::minimum_image(
                    x[axis] - static_cast<core::Real>(cell[axis]) * spacing,
                    box_size_Mpc_h);
                displacement[axis] = component;
                accumulator.displacement.add(component);
                accumulator.momentum.add(p[axis]);
            }
            accumulator.displacement_max = std::max(
                accumulator.displacement_max,
                core::scale_safe_norm3(
                    displacement[0], displacement[1], displacement[2]));
            accumulator.momentum_max = std::max(
                accumulator.momentum_max,
                core::scale_safe_norm3<long double>(p[0], p[1], p[2]));

            // Row `axis` is the edge to the next lattice site on that axis, in
            // units of the spacing.
            long double edge[3][3];
            bool unique = true;
            const std::size_t stride[3] = {n * n, n, 1};
            const core::Vec3 origin{x[0], x[1], x[2]};
            for (int axis = 0; axis < 3; ++axis) {
                const std::size_t next = cell[axis] + 1 == n
                    ? index - cell[axis] * stride[axis]
                    : index + stride[axis];
                const core::Vec3 neighbour{
                    position[0][next], position[1][next], position[2][next]};
                unique = unique
                    && math::minimum_image_displacement_is_directionally_unique(
                        origin, neighbour, box_size_Mpc_h);
                const core::Vec3 separation = math::minimum_image_displacement(
                    origin, neighbour, box_size_Mpc_h);
                edge[axis][0] = separation.x * inverse_spacing;
                edge[axis][1] = separation.y * inverse_spacing;
                edge[axis][2] = separation.z * inverse_spacing;
            }
            const long double determinant =
                edge[0][0] * (edge[1][1] * edge[2][2] - edge[2][1] * edge[1][2])
                - edge[1][0] * (edge[0][1] * edge[2][2] - edge[2][1] * edge[0][2])
                + edge[2][0] * (edge[0][1] * edge[1][2] - edge[1][1] * edge[0][2]);
            if (!unique) {
                ++accumulator.determinant_unevaluable_count;
                continue;
            }
            ++accumulator.determinant_evaluated_count;
            accumulator.determinant_min =
                std::min(accumulator.determinant_min, determinant);
            accumulator.determinant_max =
                std::max(accumulator.determinant_max, determinant);
            if (determinant <= 0.0L) ++accumulator.determinant_nonpositive_count;
        }
    }

    StructuralAccumulator total;
    for (const auto& block : blocks) total.merge(block);

    RealisedICSummary summary;
    summary.particle_count = particle_count;
    summary.displacement_rms_Mpc_h = static_cast<core::Real>(
        total.displacement.root_mean_square(particle_count));
    summary.displacement_max_Mpc_h = static_cast<core::Real>(total.displacement_max);
    summary.momentum_rms = static_cast<core::Real>(
        total.momentum.root_mean_square(particle_count));
    summary.momentum_max = static_cast<core::Real>(total.momentum_max);
    summary.forward_cell_edge_determinant_evaluated_count =
        total.determinant_evaluated_count;
    summary.forward_cell_edge_determinant_unevaluable_count =
        total.determinant_unevaluable_count;
    summary.forward_cell_edge_determinant_nonpositive_count =
        total.determinant_nonpositive_count;
    if (total.determinant_evaluated_count != 0U) {
        summary.forward_cell_edge_determinant_min =
            static_cast<core::Real>(total.determinant_min);
        summary.forward_cell_edge_determinant_max =
            static_cast<core::Real>(total.determinant_max);
    }
    return summary;
}

} // namespace ic
} // namespace hyowon
