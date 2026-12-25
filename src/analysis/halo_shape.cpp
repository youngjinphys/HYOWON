#include "hyowon/analysis/halo_shape.hpp"
#include "hyowon/math/deterministic_sum.hpp"
#include "hyowon/math/exact_binary64_product_sum.hpp"
#include "hyowon/math/periodic_box.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace hyowon {
namespace analysis {

namespace {
using WideReal = long double;
using WideVec3 = std::array<WideReal, 3>;
using WideMatrix3 = std::array<WideVec3, 3>;

bool sums_to_zero(
    std::initializer_list<math::ExactBinary64ProductTerm> terms) {
    return math::exact_binary64_product_sum_sign(terms) == 0;
}

bool exactly_collinear(const core::Vec3& a, const core::Vec3& b) {
    return sums_to_zero({{{a.y, b.z}, 2}, {{-a.z, b.y}, 2}})
        && sums_to_zero({{{a.z, b.x}, 2}, {{-a.x, b.z}, 2}})
        && sums_to_zero({{{a.x, b.y}, 2}, {{-a.y, b.x}, 2}});
}

bool exactly_coplanar(
    const core::Vec3& a,
    const core::Vec3& b,
    const core::Vec3& c) {
    return sums_to_zero({
        {{a.x, b.y, c.z}, 3}, {{a.y, b.z, c.x}, 3}, {{a.z, b.x, c.y}, 3},
        {{-a.z, b.y, c.x}, 3}, {{-a.y, b.x, c.z}, 3}, {{-a.x, b.z, c.y}, 3}});
}

struct ExactDisplacementSpan {
    std::size_t rank{0};
    core::Vec3 first{};
    core::Vec3 second{};

    void add(core::Vec3 displacement) {
        if (rank == 3
            || (displacement.x == 0.0
                && displacement.y == 0.0
                && displacement.z == 0.0)) {
            return;
        }
        if (rank == 0) {
            first = displacement;
            rank = 1;
            return;
        }
        if (rank == 1) {
            if (!exactly_collinear(first, displacement)) {
                second = displacement;
                rank = 2;
            }
            return;
        }
        if (!exactly_coplanar(first, second, displacement)) rank = 3;
    }
};

WideReal wide_dot(const core::Vec3& lhs, const core::Vec3& rhs) {
    return static_cast<WideReal>(lhs.x) * rhs.x
        + static_cast<WideReal>(lhs.y) * rhs.y
        + static_cast<WideReal>(lhs.z) * rhs.z;
}

core::Vec3 normalize(const core::Vec3& v) {
    return v / v.norm();
}

core::Vec3 narrowed(WideReal x, WideReal y, WideReal z) {
    return {
        static_cast<core::Real>(x),
        static_cast<core::Real>(y),
        static_cast<core::Real>(z)};
}

core::Vec3 cross(const core::Vec3& lhs, const core::Vec3& rhs) {
    const WideReal x = static_cast<WideReal>(lhs.y)
            * static_cast<WideReal>(rhs.z)
        - static_cast<WideReal>(lhs.z)
            * static_cast<WideReal>(rhs.y);
    const WideReal y = static_cast<WideReal>(lhs.z)
            * static_cast<WideReal>(rhs.x)
        - static_cast<WideReal>(lhs.x)
            * static_cast<WideReal>(rhs.z);
    const WideReal z = static_cast<WideReal>(lhs.x)
            * static_cast<WideReal>(rhs.y)
        - static_cast<WideReal>(lhs.y)
            * static_cast<WideReal>(rhs.x);
    return narrowed(x, y, z);
}

std::pair<core::Vec3, core::Vec3> deterministic_perpendicular_basis(
    core::Vec3 axis) {
    axis = normalize(axis);
    const core::Real ax = std::abs(axis.x);
    const core::Real ay = std::abs(axis.y);
    const core::Real az = std::abs(axis.z);
    core::Vec3 reference{1.0, 0.0, 0.0};
    if (ay <= ax && ay <= az) {
        reference = {0.0, 1.0, 0.0};
    } else if (az <= ax && az <= ay) {
        reference = {0.0, 0.0, 1.0};
    }
    core::Vec3 first = normalize(cross(axis, reference));
    core::Vec3 second = normalize(cross(axis, first));
    return {first, second};
}

void append_row_to_qr(WideMatrix3& triangular, WideVec3 row) {
    for (std::size_t pivot = 0; pivot < 3; ++pivot) {
        const WideReal diagonal = triangular[pivot][pivot];
        const WideReal incoming = row[pivot];
        const WideReal radius = std::hypot(diagonal, incoming);
        if (radius == 0.0L) continue;
        const WideReal cosine = diagonal / radius;
        const WideReal sine = incoming / radius;
        for (std::size_t column = pivot + 1; column < 3; ++column) {
            const WideReal upper = triangular[pivot][column];
            const WideReal lower = row[column];
            triangular[pivot][column] = cosine * upper + sine * lower;
            row[column] = -sine * upper + cosine * lower;
        }
        triangular[pivot][pivot] = radius;
    }
}

struct ColumnPairMoments {
    WideReal first_norm2{0.0L};
    WideReal second_norm2{0.0L};
    WideReal cross{0.0L};
};

ColumnPairMoments column_pair_moments(
    const WideMatrix3& matrix,
    std::size_t first,
    std::size_t second) {
    math::CompensatedSum first_norm2;
    math::CompensatedSum second_norm2;
    math::CompensatedSum cross;
    for (std::size_t row = 0; row < 3; ++row) {
        first_norm2.add(matrix[row][first] * matrix[row][first]);
        second_norm2.add(matrix[row][second] * matrix[row][second]);
        cross.add(matrix[row][first] * matrix[row][second]);
    }
    return {
        first_norm2.value(),
        second_norm2.value(),
        cross.value()};
}

WideReal jacobi_tangent(
    WideReal first_norm2,
    WideReal second_norm2,
    WideReal cross) {
    if (cross == 0.0L) return 0.0L;
    const WideReal delta = 0.5L * (second_norm2 - first_norm2);
    return cross / (delta + std::copysign(std::hypot(delta, cross), delta));
}

void rotate_columns(
    WideMatrix3& matrix,
    std::size_t first,
    std::size_t second,
    WideReal cosine,
    WideReal sine) {
    for (std::size_t row = 0; row < 3; ++row) {
        const WideReal first_value = matrix[row][first];
        const WideReal second_value = matrix[row][second];
        matrix[row][first] = cosine * first_value - sine * second_value;
        matrix[row][second] = sine * first_value + cosine * second_value;
    }
}

struct WideSingularSystem3 {
    std::array<WideReal, 3> singular_values{};
    WideMatrix3 right_vectors{};
};

// Sum of the squared products of different columns. A rotation of two columns
// keeps the norm of the matrix, so energies of one matrix compare directly.
WideReal offdiagonal_gram_energy(const WideMatrix3& matrix) {
    WideReal energy = 0.0L;
    for (const auto& [first, second] : {
             std::pair<std::size_t, std::size_t>{0, 1},
             {0, 2},
             {1, 2}}) {
        const WideReal coupling = column_pair_moments(matrix, first, second).cross;
        energy += coupling * coupling;
    }
    return energy;
}

WideSingularSystem3 one_sided_svd(WideMatrix3 matrix) {
    WideMatrix3 right_vectors{
        WideVec3{1.0L, 0.0L, 0.0L},
        WideVec3{0.0L, 1.0L, 0.0L},
        WideVec3{0.0L, 0.0L, 1.0L}};
    for (unsigned rotation = 0;; ++rotation) {
        if (rotation == 1024) {
            throw std::runtime_error("Shape SVD exceeded its rotation limit");
        }
        std::size_t first = 0;
        std::size_t second = 0;
        WideReal selected_tangent = 0.0L;
        WideMatrix3 selected_matrix = matrix;
        WideReal selected_energy = offdiagonal_gram_energy(matrix);
        const auto consider_pair = [&](std::size_t candidate_first,
                                       std::size_t candidate_second) {
            const auto moments = column_pair_moments(
                matrix, candidate_first, candidate_second);
            // Rounding alone leaves a cosine of this size between two columns.
            if (!(std::abs(moments.cross)
                    > std::numeric_limits<WideReal>::epsilon()
                        * std::sqrt(moments.first_norm2)
                        * std::sqrt(moments.second_norm2))) return;
            const WideReal tangent = jacobi_tangent(
                moments.first_norm2,
                moments.second_norm2,
                moments.cross);
            if (tangent == 0.0L) return;
            const WideReal cosine =
                1.0L / std::hypot(1.0L, tangent);
            const WideReal sine = tangent * cosine;
            WideMatrix3 candidate = matrix;
            rotate_columns(
                candidate,
                candidate_first,
                candidate_second,
                cosine,
                sine);
            const WideReal candidate_energy =
                offdiagonal_gram_energy(candidate);
            if (candidate_energy < selected_energy) {
                first = candidate_first;
                second = candidate_second;
                selected_tangent = tangent;
                selected_matrix = candidate;
                selected_energy = candidate_energy;
            }
        };
        consider_pair(0, 1);
        consider_pair(0, 2);
        consider_pair(1, 2);
        if (selected_tangent == 0.0L) break;

        const WideReal cosine =
            1.0L / std::hypot(1.0L, selected_tangent);
        const WideReal sine = selected_tangent * cosine;
        matrix = selected_matrix;
        rotate_columns(right_vectors, first, second, cosine, sine);
    }

    WideSingularSystem3 result;
    std::array<std::size_t, 3> order{0, 1, 2};
    std::array<WideReal, 3> singular_values{};
    for (std::size_t column = 0; column < 3; ++column) {
        singular_values[column] = std::hypot(
            matrix[0][column],
            std::hypot(matrix[1][column], matrix[2][column]));
    }
    std::stable_sort(
        order.begin(), order.end(), [&](std::size_t lhs, std::size_t rhs) {
            return singular_values[lhs] > singular_values[rhs];
        });
    for (std::size_t index = 0; index < 3; ++index) {
        result.singular_values[index] = singular_values[order[index]];
        for (std::size_t row = 0; row < 3; ++row) {
            result.right_vectors[row][index] =
                right_vectors[row][order[index]];
        }
    }
    return result;
}

core::Vec3 narrowed_axis(
    const WideMatrix3& right_vectors,
    std::size_t column) {
    const WideReal norm = std::hypot(
        right_vectors[0][column],
        std::hypot(
            right_vectors[1][column], right_vectors[2][column]));
    return normalize(narrowed(
        right_vectors[0][column] / norm,
        right_vectors[1][column] / norm,
        right_vectors[2][column] / norm));
}

// The axes are not published, and the ratios and radii computed from them do not
// depend on their signs.
std::array<core::Vec3, 3> narrowed_orthonormal_axes(
    const WideMatrix3& right_vectors) {
    const core::Vec3 major = narrowed_axis(right_vectors, 0);
    core::Vec3 intermediate = narrowed_axis(right_vectors, 1);
    const WideReal projection = wide_dot(intermediate, major);
    intermediate = normalize(narrowed(
        static_cast<WideReal>(intermediate.x)
            - projection * static_cast<WideReal>(major.x),
        static_cast<WideReal>(intermediate.y)
            - projection * static_cast<WideReal>(major.y),
        static_cast<WideReal>(intermediate.z)
            - projection * static_cast<WideReal>(major.z)));
    return {major, intermediate, normalize(cross(major, intermediate))};
}

// Set the axes and axis ratios of the shape tensor R^T R.
void set_principal_axes(
    const WideMatrix3& triangular,
    std::size_t exact_rank,
    HaloShapeResult& result) {
    auto singular = one_sided_svd(triangular);
    for (std::size_t index = exact_rank; index < 3; ++index) {
        singular.singular_values[index] = 0.0L;
    }
    const auto axes = narrowed_orthonormal_axes(singular.right_vectors);
    const auto q = static_cast<core::Real>(
        singular.singular_values[1] / singular.singular_values[0]);
    const auto s = static_cast<core::Real>(
        singular.singular_values[2] / singular.singular_values[0]);
    result.major_axis = axes[0];
    result.intermediate_axis = axes[1];
    result.minor_axis = axes[2];
    result.axis_ratio_b_over_a = q;
    result.axis_ratio_c_over_a = s;
    if (q == 1.0 && s == 1.0) {
        result.major_axis = {1.0, 0.0, 0.0};
        result.intermediate_axis = {0.0, 1.0, 0.0};
        result.minor_axis = {0.0, 0.0, 1.0};
    } else if (q == s) {
        std::tie(result.intermediate_axis, result.minor_axis) =
            deterministic_perpendicular_basis(axes[0]);
    } else if (q == 1.0) {
        std::tie(result.major_axis, result.intermediate_axis) =
            deterministic_perpendicular_basis(axes[2]);
    }
}

// Squared radius of a displacement in the metric of the axes and axis ratios.
WideReal ellipsoidal_radius_squared(
    const core::Vec3& displacement,
    const HaloShapeResult& metric) {
    const WideReal a = wide_dot(displacement, metric.major_axis);
    const WideReal b = wide_dot(displacement, metric.intermediate_axis)
        / metric.axis_ratio_b_over_a;
    const WideReal c = wide_dot(displacement, metric.minor_axis)
        / metric.axis_ratio_c_over_a;
    return a * a + b * b + c * c;
}

// Spread of the relative weights that two metrics give to the members.
WideReal reduced_weight_residual(
    const core::ParticleStore& particles,
    const core::Vec3& center,
    core::Real box_size,
    std::span<const std::size_t> member_indices,
    const HaloShapeResult& previous,
    const HaloShapeResult& current) {
    WideReal minimum_log_change = std::numeric_limits<WideReal>::infinity();
    WideReal maximum_log_change = -std::numeric_limits<WideReal>::infinity();
    for (const std::size_t index : member_indices) {
        const core::Vec3 displacement = math::minimum_image_displacement(
            center, particles.position(index), box_size);
        const WideReal previous_radius =
            ellipsoidal_radius_squared(displacement, previous);
        // A member on the center has no direction and no weight.
        if (previous_radius == 0.0L) continue;
        const WideReal log_change = std::log(
            ellipsoidal_radius_squared(displacement, current) / previous_radius);
        minimum_log_change = std::min(minimum_log_change, log_change);
        maximum_log_change = std::max(maximum_log_change, log_change);
    }
    return maximum_log_change - minimum_log_change;
}

// The shape of the members, whose displacements span exact_rank >= 1
// dimensions. The reduced tensor weighs each member with the inverse square of
// its radius in the metric given by the axes and axis ratios of metric.
HaloShapeResult solve_shape(
    const core::ParticleStore& particles,
    const core::Vec3& center,
    core::Real box_size,
    std::span<const std::size_t> member_indices,
    std::size_t exact_rank,
    HaloShapeResult metric,
    bool reduced) {
    if (reduced) {
        metric.major_axis = normalize(metric.major_axis);
        metric.intermediate_axis = normalize(metric.intermediate_axis);
        metric.minor_axis = normalize(metric.minor_axis);
    }

    const auto tensor_weight = [&](const core::Vec3& r, core::Real mass) -> WideReal {
        if (!reduced) return mass;
        const WideReal radius = ellipsoidal_radius_squared(r, metric);
        return radius == 0.0L ? 0.0L : mass / radius;
    };

    WideMatrix3 triangular{};
    for (const std::size_t index : member_indices) {
        const core::Vec3 r = math::minimum_image_displacement(
            center, particles.position(index), box_size);
        const WideReal row_weight =
            std::sqrt(tensor_weight(r, particles.mass_at(index)));
        append_row_to_qr(
            triangular,
            {row_weight * r.x, row_weight * r.y, row_weight * r.z});
    }

    HaloShapeResult result = metric;
    set_principal_axes(triangular, exact_rank, result);

    // (1-q^2)/(1-s^2), factored so that values near one are not squared before
    // the subtraction. A reported s == 1 leaves the ratio undefined;
    // see triaxiality_defined().
    const WideReal q = static_cast<WideReal>(result.axis_ratio_b_over_a);
    const WideReal s = static_cast<WideReal>(result.axis_ratio_c_over_a);
    result.triaxiality = s == 1.0L ? 0.0 : static_cast<core::Real>(
        (1.0L - q) * (1.0L + q) / ((1.0L - s) * (1.0L + s)));
    return result;
}

} // namespace

HaloShapeResult HaloShapeAnalyzer::compute(
    const core::ParticleStore& particles,
    core::Vec3 center,
    core::Real box_size,
    std::span<const std::size_t> member_indices,
    const HaloShapeOptions& options) {
    HaloShapeResult unavailable;
    unavailable.particle_count = member_indices.size();
    ExactDisplacementSpan span;
    for (const std::size_t index : member_indices) {
        const core::Vec3 displacement = math::minimum_image_displacement(
            center, particles.position(index), box_size);
        if (displacement.x != 0.0
            || displacement.y != 0.0
            || displacement.z != 0.0) {
            ++unavailable.directional_particle_count;
        }
        span.add(displacement);
    }

    if (member_indices.size() < 3) return unavailable;
    if (span.rank == 0) {
        unavailable.status = "zero_spatial_extent";
        return unavailable;
    }

    int iteration = 0;
    try {
        HaloShapeResult shape = unavailable;
        if (options.use_reduced_tensor) {
            // The plain tensor supplies the first metric.
            shape = solve_shape(
                particles, center, box_size, member_indices, span.rank,
                shape, false);
        }
        while (true) {
            if (options.use_reduced_tensor
                && shape.axis_ratio_c_over_a < minimum_reduced_c_over_a) {
                unavailable.status = "rank_deficient_reduced_metric";
                unavailable.iterations = iteration;
                return unavailable;
            }
            if (shape.converged || iteration == options.max_iterations) return shape;
            ++iteration;
            const HaloShapeResult previous = shape;
            shape = solve_shape(
                particles, center, box_size, member_indices, span.rank,
                previous, options.use_reduced_tensor);
            shape.iterations = iteration;
            shape.converged = !options.use_reduced_tensor
                || reduced_weight_residual(
                    particles, center, box_size, member_indices,
                    previous, shape)
                    <= static_cast<WideReal>(options.convergence_tolerance);
            shape.status = shape.converged
                ? "computed_converged" : "computed_not_converged";
        }
    } catch (const std::runtime_error&) {
        unavailable.status = "solver_indeterminate";
        unavailable.iterations = iteration;
        return unavailable;
    }
}

} // namespace analysis
} // namespace hyowon
