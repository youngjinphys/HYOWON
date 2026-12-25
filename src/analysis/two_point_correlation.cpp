#include "hyowon/analysis/two_point_correlation.hpp"

#include "hyowon/analysis/spectral_numeric.hpp"
#include "hyowon/math/periodic_box.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#ifdef HYOWON_HAS_OPENMP
#include <omp.h>
#endif

namespace hyowon::analysis {
namespace {

std::vector<core::Real> make_edges(const TwoPointOptions& options) {
    const auto bin_count = static_cast<std::size_t>(options.num_bins);
    const core::Real width = (options.max_radius - options.min_radius)
        / static_cast<core::Real>(bin_count);
    std::vector<core::Real> edges(bin_count + 1);
    for (std::size_t edge = 0; edge < bin_count; ++edge) {
        edges[edge] = options.logarithmic_bins
            ? detail::logarithmic_bin_edge(
                options.min_radius, options.max_radius, edge, bin_count)
            : options.min_radius + static_cast<core::Real>(edge) * width;
    }
    edges[bin_count] = options.max_radius;
    if (std::adjacent_find(
            edges.begin(), edges.end(), std::greater_equal<>{})
        != edges.end()) {
        throw std::overflow_error(
            "Two-point correlation bin edges are not strictly representable");
    }
    return edges;
}

// Number of edges at or below the exact distance of two wrapped points.
std::size_t edges_reached(
    const std::vector<core::Real>& edges,
    const core::Vec3& first,
    const core::Vec3& second,
    core::Real box_size) {
    const auto reaches = [&](std::size_t edge) {
        return math::minimum_image_distance_to_radius_compare(
            first, second, box_size, edges[edge]) >= 0;
    };
    // The rounded distance only starts the search.
    const core::Real rounded = core::scale_safe_norm3(
        math::minimum_image_distance(first.x, second.x, box_size),
        math::minimum_image_distance(first.y, second.y, box_size),
        math::minimum_image_distance(first.z, second.z, box_size));
    auto count = static_cast<std::size_t>(
        std::upper_bound(edges.begin(), edges.end(), rounded) - edges.begin());
    while (count < edges.size() && reaches(count)) ++count;
    while (count > 0 && !reaches(count - 1)) --count;
    return count;
}

// Points by cell. The cells are at least about max_radius wide.
struct CellGrid {
    std::size_t cells_per_dimension;
    core::Real cell_width;
    std::unordered_map<std::size_t, std::vector<std::size_t>> occupied;

    std::size_t axis_cell(core::Real coordinate) const {
        return std::min(
            static_cast<std::size_t>(coordinate / cell_width),
            cells_per_dimension - 1);
    }
    std::size_t cell_id(std::size_t x, std::size_t y, std::size_t z) const {
        return (x * cells_per_dimension + y) * cells_per_dimension + z;
    }
};

CellGrid build_cell_grid(
    std::span<const core::Vec3> points,
    core::Real box_size,
    core::Real max_radius) {
    CellGrid grid;
    grid.cells_per_dimension = static_cast<std::size_t>(
        std::min(box_size / max_radius, core::Real{1024.0}));
    grid.cell_width =
        box_size / static_cast<core::Real>(grid.cells_per_dimension);
    grid.occupied.reserve(points.size());
    for (std::size_t index = 0; index < points.size(); ++index) {
        grid.occupied[grid.cell_id(
            grid.axis_cell(points[index].x),
            grid.axis_cell(points[index].y),
            grid.axis_cell(points[index].z))].push_back(index);
    }
    return grid;
}

// Pairs of points by the number of edges their distance reaches.
std::vector<std::size_t> count_pairs(
    std::span<const core::Vec3> points,
    core::Real box_size,
    const std::vector<core::Real>& edges) {
    const CellGrid grid = build_cell_grid(points, box_size, edges.back());
    const std::size_t cells = grid.cells_per_dimension;
    // One cell beyond the reach of max_radius covers the rounding of the cell
    // coordinates; the exact distances decide.
    const std::size_t reach = static_cast<std::size_t>(
        std::ceil(edges.back() / grid.cell_width)) + 1;
    const std::size_t width = std::min(2 * reach + 1, cells);
    const auto first_cell = [&](core::Real coordinate) {
        return width == cells
            ? 0 : grid.axis_cell(coordinate) + cells - reach;
    };

    std::size_t workers = 1;
#ifdef HYOWON_HAS_OPENMP
    workers = static_cast<std::size_t>(omp_get_max_threads());
#endif
    std::vector<std::vector<std::size_t>> counts(
        workers, std::vector<std::size_t>(edges.size() + 1, 0));
#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel for schedule(static) num_threads(static_cast<int>(workers))
#endif
    for (std::size_t first = 0; first < points.size(); ++first) {
#ifdef HYOWON_HAS_OPENMP
        auto& local = counts[static_cast<std::size_t>(omp_get_thread_num())];
#else
        auto& local = counts[0];
#endif
        const core::Vec3& point = points[first];
        const std::size_t x_first = first_cell(point.x);
        const std::size_t y_first = first_cell(point.y);
        const std::size_t z_first = first_cell(point.z);
        for (std::size_t x = x_first; x < x_first + width; ++x) {
            for (std::size_t y = y_first; y < y_first + width; ++y) {
                for (std::size_t z = z_first; z < z_first + width; ++z) {
                    const auto cell = grid.occupied.find(
                        grid.cell_id(x % cells, y % cells, z % cells));
                    if (cell == grid.occupied.end()) continue;
                    for (const std::size_t second : cell->second) {
                        if (second <= first) continue;
                        ++local[edges_reached(
                            edges, point, points[second], box_size)];
                    }
                }
            }
        }
    }

    for (std::size_t worker = 1; worker < workers; ++worker) {
        for (std::size_t bin = 0; bin < counts[0].size(); ++bin) {
            counts[0][bin] += counts[worker][bin];
        }
    }
    return std::move(counts[0]);
}

core::Real periodic_shell_probability(
    core::Real radius_low,
    core::Real radius_high,
    core::Real box_size) {
    const long double lo = static_cast<long double>(radius_low)
        / static_cast<long double>(box_size);
    const long double hi = static_cast<long double>(radius_high)
        / static_cast<long double>(box_size);
    const long double shell = (hi - lo)
        * (hi * hi + hi * lo + lo * lo);
    return static_cast<core::Real>(
        (4.0L * std::numbers::pi_v<long double> / 3.0L) * shell);
}

} // namespace

void require_two_point_radius_support(core::Real box_size, core::Real max_radius) {
    if (max_radius > 0.5 * box_size) {
        throw std::invalid_argument(
            "Two-point correlation max_radius exceeds L/2, the exact spherical-shell support");
    }
}

TwoPointResult compute_two_point_correlation(
    std::span<const core::Vec3> points,
    core::Real box_size,
    const TwoPointOptions& options) {
    const std::vector<core::Real> edges = make_edges(options);
    const std::vector<std::size_t> pairs = count_pairs(points, box_size, edges);
    const long double n = static_cast<long double>(points.size());
    const long double all_pairs = n * (n - 1.0L) / 2.0L;

    TwoPointResult result;
    result.point_count = points.size();
    result.bins.resize(edges.size() - 1);
    for (std::size_t index = 0; index < result.bins.size(); ++index) {
        auto& bin = result.bins[index];
        bin.radius_low = edges[index];
        bin.radius_high = edges[index + 1];
        bin.radius_midpoint = options.logarithmic_bins
            ? std::sqrt(bin.radius_low) * std::sqrt(bin.radius_high)
            : std::midpoint(bin.radius_low, bin.radius_high);
        bin.pair_count = pairs[index + 1];
        result.pair_count_in_range += bin.pair_count;
        bin.pair_fraction = static_cast<core::Real>(
            static_cast<long double>(bin.pair_count) / all_pairs);
        bin.expected_pair_probability = periodic_shell_probability(
            bin.radius_low, bin.radius_high, box_size);
        bin.xi = bin.pair_fraction / bin.expected_pair_probability - 1.0;
    }
    return result;
}

} // namespace hyowon::analysis
