#include "hyowon/halo/density_peak_deblender.hpp"

#include "hyowon/core/loop_failure.hpp"
#include "hyowon/halo/periodic_neighbor_index.hpp"
#include "hyowon/math/exact_positive_sum.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <mutex>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace hyowon::halo {
namespace {

// Log of V_torus(r) / (4*pi*r^3/3). The points within minimum-image distance
// r form the Euclidean ball cut by the cube [-L/2, L/2]^3, which is the whole
// ball only for r <= L/2. With s = 2r/L, inclusion-exclusion removes six face
// caps and restores twelve two-face overlaps; no three faces overlap below
// s = sqrt(3), where the cut ball fills the box. The breakpoints s^2 = 1, 2, 3
// are geometric. The correction is exactly zero for r <= L/2.
long double periodic_ball_log_volume_correction(
    long double log_radius,
    core::Real box_size) {
    const long double log_s = log_radius
        - std::log(static_cast<long double>(box_size)) + std::log(2.0L);
    if (log_s <= 0.0L) return 0.0L;

    const long double s = std::exp(log_s);
    const long double s2 = s * s;
    const long double s3 = s * s2;
    const long double pi = std::numbers::pi_v<long double>;
    const long double sphere_fraction = pi * s3 / 6.0L;
    if (s2 >= 3.0L) return -std::log(sphere_fraction);

    const long double cap_height = s - 1.0L;
    long double volume_difference =
        -pi * cap_height * cap_height * (2.0L * s + 1.0L) / 4.0L;
    if (s2 > 2.0L) {
        const long double d = std::sqrt(s2 - 2.0L);
        // Twelve edge overlaps in units of L^3.
        volume_difference += s3 * std::atan(s * d)
            - (3.0L * s2 - 1.0L) * std::atan(d) + d;
    }
    // The face-cap term is small near s = 1; log1p keeps it.
    return std::log1p(volume_difference / sphere_fraction);
}

// Exact k nearest neighbours of the points themselves, in a periodic box. The
// tree only discards what rounded distances with a margin prove to be too far;
// RadialOrder decides everything else.
class PeriodicKdTree {
public:
    PeriodicKdTree(
        const std::vector<core::Vec3>& points,
        core::Real box_size)
        : points_(points),
          box_size_(box_size),
          margin_(2.0 * std::numeric_limits<core::Real>::epsilon() * box_size),
          order_(points.size()) {
        std::iota(order_.begin(), order_.end(), std::size_t{0});
        build(0, order_.size());
    }

    // Replaces neighbors by the k points closest to the given one, itself
    // excluded, closest first and by index at equal distance.
    void find_neighbors(
        std::size_t point,
        std::size_t k,
        std::vector<RadialMember>& neighbors) const {
        neighbors.clear();
        Query query{point, k, RadialOrder(points_[point], box_size_), neighbors};
        visit(0, query);
        std::sort_heap(neighbors.begin(), neighbors.end(), query.order);
    }

private:
    static constexpr std::size_t leaf_size = 16;

    struct Node {
        core::Vec3 lower;
        core::Vec3 upper;
        std::size_t begin;
        std::size_t end;
        // The left child follows its parent. Zero marks a leaf.
        std::size_t right_child;
    };

    struct Query {
        std::size_t point;
        std::size_t k;
        RadialOrder order;
        // Heap with the farthest neighbour in front.
        std::vector<RadialMember>& neighbors;
        // Upper bound of its squared distance once there are k of them.
        long double limit{std::numeric_limits<long double>::infinity()};
    };

    void build(std::size_t begin, std::size_t end) {
        core::Vec3 lower = points_[order_[begin]];
        core::Vec3 upper = lower;
        for (std::size_t i = begin + 1; i < end; ++i) {
            const core::Vec3& point = points_[order_[i]];
            lower = {std::min(lower.x, point.x),
                     std::min(lower.y, point.y),
                     std::min(lower.z, point.z)};
            upper = {std::max(upper.x, point.x),
                     std::max(upper.y, point.y),
                     std::max(upper.z, point.z)};
        }
        const std::size_t node = nodes_.size();
        nodes_.push_back({lower, upper, begin, end, 0});
        if (end - begin <= leaf_size) return;

        const core::Vec3 span{
            upper.x - lower.x, upper.y - lower.y, upper.z - lower.z};
        core::Real core::Vec3::* axis = &core::Vec3::x;
        if (span.y > span.*axis) axis = &core::Vec3::y;
        if (span.z > span.*axis) axis = &core::Vec3::z;
        const auto at = [&](std::size_t i) {
            return order_.begin() + static_cast<std::ptrdiff_t>(i);
        };
        const std::size_t middle = begin + (end - begin) / 2;
        std::nth_element(
            at(begin), at(middle), at(end),
            [&](std::size_t lhs, std::size_t rhs) {
                return points_[lhs].*axis < points_[rhs].*axis;
            });
        build(begin, middle);
        nodes_[node].right_child = nodes_.size();
        build(middle, end);
    }

    // Squared periodic distance from a point to the box [lower, upper], with
    // margin added to the distance along each axis. The rounding of that
    // distance is at most half of margin_, and the other half outweighs the
    // rounding of the squares and their sum: -margin_ gives a lower and
    // +margin_ an upper bound of the exact value.
    long double squared_distance_bound(
        const core::Vec3& point,
        const core::Vec3& lower,
        const core::Vec3& upper,
        long double margin) const {
        const auto axis_square = [&](
            core::Real x, core::Real low, core::Real high) {
            core::Real distance = 0.0;
            if (x < low) distance = std::min(low - x, box_size_ - (high - x));
            if (x > high) distance = std::min(x - high, box_size_ - (x - low));
            const long double bound = std::max(0.0L, distance + margin);
            return bound * bound;
        };
        return axis_square(point.x, lower.x, upper.x)
            + axis_square(point.y, lower.y, upper.y)
            + axis_square(point.z, lower.z, upper.z);
    }

    bool too_far(
        const Query& query,
        const core::Vec3& lower,
        const core::Vec3& upper) const {
        return squared_distance_bound(
            points_[query.point], lower, upper, -margin_) > query.limit;
    }

    void consider(std::size_t candidate, Query& query) const {
        const core::Vec3& position = points_[candidate];
        if (candidate == query.point
            || too_far(query, position, position)) {
            return;
        }
        auto& neighbors = query.neighbors;
        const RadialMember member = query.order.member(position, candidate);
        if (neighbors.size() == query.k) {
            if (!query.order(member, neighbors.front())) return;
            std::pop_heap(neighbors.begin(), neighbors.end(), query.order);
            neighbors.pop_back();
        }
        neighbors.push_back(member);
        std::push_heap(neighbors.begin(), neighbors.end(), query.order);
        if (neighbors.size() == query.k) {
            const core::Vec3& farthest = neighbors.front().position;
            query.limit = squared_distance_bound(
                points_[query.point], farthest, farthest, margin_);
        }
    }

    void visit(std::size_t index, Query& query) const {
        const Node& node = nodes_[index];
        if (too_far(query, node.lower, node.upper)) return;
        if (node.right_child == 0) {
            for (std::size_t i = node.begin; i < node.end; ++i) {
                consider(order_[i], query);
            }
            return;
        }
        // The closer child first, so that the limit shrinks early.
        const auto distance = [&](std::size_t child) {
            return squared_distance_bound(
                points_[query.point],
                nodes_[child].lower, nodes_[child].upper, 0.0L);
        };
        std::size_t first = index + 1;
        std::size_t second = node.right_child;
        if (distance(second) < distance(first)) std::swap(first, second);
        visit(first, query);
        visit(second, query);
    }

    const std::vector<core::Vec3>& points_;
    core::Real box_size_;
    long double margin_;
    // Points in the order of the leaves.
    std::vector<std::size_t> order_;
    std::vector<Node> nodes_;
};

// Calls function(point, neighbors) for every point, in parallel and in no
// particular order.
template <typename Function>
void for_each_neighbor_set(
    std::size_t point_count,
    const PeriodicKdTree& tree,
    std::size_t k,
    Function&& function) {
    core::LoopFailure failure;
#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel if(point_count >= 256)
#endif
    {
        std::vector<RadialMember> neighbors;
#ifdef HYOWON_HAS_OPENMP
        #pragma omp for schedule(dynamic, 8)
#endif
        for (std::size_t point = 0; point < point_count; ++point) {
            failure.run(point, [&] {
                neighbors.reserve(k);
                tree.find_neighbors(point, k, neighbors);
                function(point, neighbors);
            });
        }
    }
    failure.rethrow();
}

// Mean density of the sphere around a point that reaches its k-th neighbour,
// with the masses of the point and of all k neighbours.
core::Real sphere_density(
    const math::ExactPositiveDoubleSum& mass,
    const RadialMember& farthest,
    core::Real box_size) {
    const auto [mantissa, exponent] = farthest.squared_distance_key;
    if (mantissa == 0.0) {
        throw std::invalid_argument(
            "Density peak k-neighbour radius is singular; coincident particle positions make the estimator undefined");
    }
    const long double log_radius = 0.5L * (
        std::log(static_cast<long double>(mantissa))
        + static_cast<long double>(exponent) * std::log(2.0L));
    return static_cast<core::Real>(std::exp(
        mass.log_value()
        - std::log((4.0L / 3.0L) * std::numbers::pi_v<long double>)
        - 3.0L * log_radius
        - periodic_ball_log_volume_correction(log_radius, box_size)));
}

std::size_t find_root(
    std::vector<std::size_t>& parents,
    std::size_t value) {
    std::size_t root = value;
    while (parents[root] != root) root = parents[root];
    while (parents[value] != root) {
        value = std::exchange(parents[value], root);
    }
    return root;
}

// Density at a crossing between the basins of two peaks. Peaks are numbered in
// order of particle ID.
struct BasinSaddle {
    std::size_t first_peak;
    std::size_t second_peak;
    core::Real density;
};

// Sort the saddles into merge order: highest first, equal ones by the denser,
// then the fainter of their two peaks, and only then by the peak particle IDs,
// which are labels. Then drop each saddle whose basins earlier ones already
// connect, which leaves fewer entries than basins. A dropped saddle can never
// merge anything: either its basins have merged along that connection, or a
// refused saddle on it bounds each of their two components, and the refusal
// condition also holds for this lower saddle.
void keep_spanning_saddles(
    std::vector<BasinSaddle>& saddles,
    const std::vector<core::Real>& peak_densities,
    std::vector<std::size_t>& parents) {
    const auto peaks = [&](const BasinSaddle& saddle) {
        return std::minmax(
            peak_densities[saddle.first_peak],
            peak_densities[saddle.second_peak]);
    };
    std::sort(
        saddles.begin(), saddles.end(),
        [&](const BasinSaddle& lhs, const BasinSaddle& rhs) {
            if (lhs.density != rhs.density) return lhs.density > rhs.density;
            const auto [lhs_low, lhs_high] = peaks(lhs);
            const auto [rhs_low, rhs_high] = peaks(rhs);
            if (lhs_high != rhs_high) return lhs_high > rhs_high;
            if (lhs_low != rhs_low) return lhs_low > rhs_low;
            if (lhs.first_peak != rhs.first_peak) return lhs.first_peak < rhs.first_peak;
            return lhs.second_peak < rhs.second_peak;
        });
    std::iota(parents.begin(), parents.end(), std::size_t{0});
    std::size_t kept = 0;
    for (const BasinSaddle saddle : saddles) {
        const std::size_t first = find_root(parents, saddle.first_peak);
        const std::size_t second = find_root(parents, saddle.second_peak);
        if (first == second) continue;
        parents[second] = first;
        saddles[kept++] = saddle;
    }
    saddles.resize(kept);
}

// saddle >= ratio * lower_peak, including exact equality. fma rounds the exact
// residual once. The least mass of a particle keeps a nonzero residual far above
// the underflow range, so the sign is exact.
bool saddle_allows_merge(core::Real saddle, core::Real lower_peak, core::Real ratio) {
    return std::fma(ratio, lower_peak, -saddle) <= 0.0;
}

} // namespace

std::vector<DensityPeakRecord> deblend_density_peaks(
    const core::ParticleStore& particles,
    const FoFMembership& candidate,
    core::Real box_size,
    std::size_t k,
    core::Real merge_ratio) {
    const std::vector<std::size_t>& members = candidate.particle_indices;
    const std::size_t count = members.size();

    // A point is a position in the list of members, whose order is that of the
    // particle IDs: ties below are decided by index.
    std::vector<core::Vec3> points;
    points.reserve(count);
    for (const std::size_t member : members) {
        points.push_back(particles.position(member));
    }

    std::vector<core::Real> densities(count);
    std::vector<std::size_t> basins(count);
    std::vector<std::size_t> peaks;
    std::vector<core::Real> peak_densities;
    std::vector<std::size_t> merge_parents;
    std::vector<BasinSaddle> saddles;
    {
        const PeriodicKdTree tree(points, box_size);
        for_each_neighbor_set(
            count, tree, k,
            [&](std::size_t point, const std::vector<RadialMember>& neighbors) {
                math::ExactPositiveDoubleSum mass;
                mass.add(particles.mass_at(members[point]));
                for (const RadialMember& neighbor : neighbors) {
                    mass.add(particles.mass_at(members[neighbor.particle_index]));
                }
                densities[point] = sphere_density(mass, neighbors.back(), box_size);
            });

        // Each point belongs to the peak that steepest ascent reaches from it.
        const auto denser = [&](std::size_t lhs, std::size_t rhs) {
            if (densities[lhs] != densities[rhs]) {
                return densities[lhs] > densities[rhs];
            }
            return lhs < rhs;
        };
        for_each_neighbor_set(
            count, tree, k,
            [&](std::size_t point, const std::vector<RadialMember>& neighbors) {
                std::size_t best = point;
                for (const RadialMember& neighbor : neighbors) {
                    if (denser(neighbor.particle_index, best)) {
                        best = neighbor.particle_index;
                    }
                }
                basins[point] = best;
            });
        for (std::size_t point = 0; point < count; ++point) {
            if (find_root(basins, point) == point) {
                peaks.push_back(point);
                peak_densities.push_back(densities[point]);
            }
        }
        for (std::size_t& basin : basins) {
            basin = static_cast<std::size_t>(
                std::lower_bound(peaks.begin(), peaks.end(), basin)
                - peaks.begin());
        }

        // The list is reduced to fewer entries than peaks whenever it holds
        // twice as many, so it never outgrows this reservation.
        merge_parents.resize(peaks.size());
        saddles.reserve(2 * peaks.size());
        std::mutex saddles_mutex;
        // Most groups have one peak and no saddle.
        if (peaks.size() > 1) for_each_neighbor_set(
            count, tree, k,
            [&](std::size_t point, const std::vector<RadialMember>& neighbors) {
                for (const RadialMember& neighbor : neighbors) {
                    const auto [first, second] = std::minmax(
                        {basins[point], basins[neighbor.particle_index]});
                    if (first == second) continue;
                    const core::Real density = std::min(
                        densities[point], densities[neighbor.particle_index]);
                    // Component peaks are never below initial peaks, so a
                    // saddle that fails here can never merge its basins.
                    if (!saddle_allows_merge(
                            density,
                            std::min(peak_densities[first], peak_densities[second]),
                            merge_ratio)) {
                        continue;
                    }
                    const std::lock_guard lock(saddles_mutex);
                    saddles.push_back({first, second, density});
                    if (saddles.size() >= 2 * peaks.size()) {
                        keep_spanning_saddles(
                            saddles, peak_densities, merge_parents);
                    }
                }
            });
    }

    // Every root is the strongest peak of its component. One descending pass is
    // enough: component peaks only grow, so a refused saddle, and every lower
    // one between the same components, stays refused.
    keep_spanning_saddles(saddles, peak_densities, merge_parents);
    std::iota(merge_parents.begin(), merge_parents.end(), std::size_t{0});
    for (const BasinSaddle& saddle : saddles) {
        std::size_t stronger = find_root(merge_parents, saddle.first_peak);
        std::size_t weaker = find_root(merge_parents, saddle.second_peak);
        if (peak_densities[weaker] > peak_densities[stronger]
            || (peak_densities[weaker] == peak_densities[stronger]
                && weaker < stronger)) {
            std::swap(stronger, weaker);
        }
        if (saddle_allows_merge(
                saddle.density, peak_densities[weaker], merge_ratio)) {
            merge_parents[weaker] = stronger;
        }
    }

    std::vector<DensityPeakRecord> result(peaks.size());
    for (std::size_t peak = 0; peak < peaks.size(); ++peak) {
        const std::size_t retained = find_root(merge_parents, peak);
        const std::size_t member = members[peaks[peak]];
        DensityPeakRecord& record = result[peak];
        record.peak_particle_id = particles.get_ids()[member];
        record.peak_particle_index = member;
        record.position = points[peaks[peak]];
        record.density = peak_densities[peak];
        if (retained != peak) {
            record.merged_into_peak_particle_id =
                particles.get_ids()[members[peaks[retained]]];
        }
    }
    std::vector<std::size_t> basin_sizes(peaks.size(), 0);
    for (std::size_t& basin : basins) {
        basin = find_root(merge_parents, basin);
        ++basin_sizes[basin];
    }
    for (std::size_t peak = 0; peak < peaks.size(); ++peak) {
        result[peak].particle_indices.reserve(basin_sizes[peak]);
    }
    for (std::size_t point = 0; point < count; ++point) {
        result[basins[point]].particle_indices.push_back(members[point]);
    }
    return result;
}

} // namespace hyowon::halo
