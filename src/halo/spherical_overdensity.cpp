#include "hyowon/halo/spherical_overdensity.hpp"

#include "hyowon/core/loop_failure.hpp"
#include "hyowon/cosmology/units.hpp"
#include "hyowon/halo/periodic_neighbor_index.hpp"
#include "hyowon/math/exact_positive_sum.hpp"
#include "hyowon/runtime/thread_policy.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace hyowon::halo {
namespace {

// E(a)^2 a^3 of flat matter plus Lambda.
long double comoving_e_squared(const SOContext& context, core::Real scale_factor) {
    const long double a = scale_factor;
    return context.omega_m + context.omega_lambda * a * a * a;
}

// Radius of the sphere in which mass has the target mean density.
core::Real crossing_radius(
    core::Real mass,
    core::Real overdensity,
    core::Real reference_density) {
    return static_cast<core::Real>(std::cbrt(
        3.0L * mass / (4.0L * std::numbers::pi_v<long double> * overdensity * reference_density)));
}

// Work buffers of one thread.
struct Workspace {
    std::vector<std::size_t> collected;
    std::vector<RadialMember> members;
};

std::optional<SOCrossing> find_crossing(
    const PeriodicNeighborIndex& index,
    const core::ParticleStore& particles,
    core::Real box_size,
    const core::Vec3& center,
    core::Real reference_density,
    core::Real overdensity,
    Workspace& workspace) {
    const core::Real max_radius = 0.5 * box_size;
    const RadialOrder order(center, box_size);
    auto& members = workspace.members;

    for (core::Real query_radius = std::min(max_radius, index.cell_width());;
         query_radius = std::min(max_radius, 2.0 * query_radius)) {
        index.collect_within(center, query_radius, workspace.collected);
        order.sort(particles, workspace.collected, members);

        SOCrossing crossing;
        const auto encloses = [&](const RadialMember& member) {
            return order.compare(member, crossing.radius) <= 0;
        };
        // Add whole shells of equal distance for as long as the next one lies
        // within the crossing radius of the mass inside it.
        math::ExactPositiveDoubleSum mass;
        std::size_t& enclosed = crossing.particle_count;
        while (enclosed < members.size()
               && (enclosed == 0 || encloses(members[enclosed]))) {
            const RadialMember& shell = members[enclosed];
            do {
                mass.add(particles.mass_at(members[enclosed].particle_index));
                ++enclosed;
            } while (enclosed < members.size()
                     && order.compare(shell, members[enclosed]) == 0);
            crossing.mass = mass.value();
            crossing.radius = crossing_radius(
                crossing.mass, overdensity, reference_density);
        }

        if (enclosed != 0) {
            if (!encloses(members.front())) return std::nullopt;
            // Settled by a particle beyond the crossing, or by a query that
            // reaches it.
            if (enclosed < members.size() || crossing.radius <= query_radius) return crossing;
        }
        if (query_radius >= max_radius) return std::nullopt;
    }
}

std::size_t choose_worker_count(
    const SOContext& context,
    std::size_t particle_count,
    std::size_t center_count) {
    const std::size_t workers =
        runtime::host_parallel_worker_capacity(center_count);
    if (context.memory_budget_bytes == 0) return workers;

    const std::size_t shared_bytes =
        PeriodicNeighborIndex::storage_bytes(particle_count)
        + center_count * sizeof(std::optional<SOCrossing>);
    // An aperture can hold every particle.
    const std::size_t worker_bytes =
        particle_count * (sizeof(std::size_t) + sizeof(RadialMember));
    if (context.memory_budget_bytes < shared_bytes + worker_bytes) {
        throw std::runtime_error(
            "--analysis-memory-budget-gib cannot hold the exact SO index, "
            "the results and one worker");
    }
    return std::min(
        workers,
        (context.memory_budget_bytes - shared_bytes) / worker_bytes);
}

} // namespace

std::string_view so_reference_density_name(
    SOReferenceDensity reference) noexcept {
    return reference == SOReferenceDensity::MeanMatter
        ? "mean_matter" : "critical";
}

core::Real so_reference_density(
    const SOContext& context,
    SOReferenceDensity reference,
    core::Real scale_factor) {
    if (reference == SOReferenceDensity::MeanMatter) {
        return cosmology::units::rho_crit0 * context.omega_m;
    }
    return static_cast<core::Real>(
        cosmology::units::rho_crit0 * comoving_e_squared(context, scale_factor));
}

core::Real bryan_norman_overdensity(
    const SOContext& context,
    core::Real scale_factor) {
    const auto omega_m = static_cast<core::Real>(
        context.omega_m / comoving_e_squared(context, scale_factor));
    const core::Real x = omega_m - 1.0;
    constexpr core::Real pi = std::numbers::pi;
    return 18.0 * pi * pi + 82.0 * x - 39.0 * x * x;
}

std::vector<std::optional<SOCrossing>> find_so_crossings(
    const SOContext& context,
    const core::ParticleStore& particles,
    const std::vector<core::Vec3>& centers,
    core::Real reference_density,
    core::Real overdensity) {
    std::vector<std::optional<SOCrossing>> result(centers.size());
    if (centers.empty()) return result;

    const int workers = static_cast<int>(choose_worker_count(
        context, particles.num_owned_particles(), centers.size()));
    const PeriodicNeighborIndex index(particles, context.box_size);
    core::LoopFailure failure;
#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel num_threads(workers) if(workers > 1)
#else
    (void)workers;
#endif
    {
        Workspace workspace;
#ifdef HYOWON_HAS_OPENMP
        #pragma omp for schedule(dynamic)
#endif
        for (std::size_t center = 0; center < centers.size(); ++center) {
            failure.run(center, [&] {
                result[center] = find_crossing(
                    index,
                    particles,
                    context.box_size,
                    centers[center],
                    reference_density,
                    overdensity,
                    workspace);
            });
        }
    }
    failure.rethrow();
    return result;
}

} // namespace hyowon::halo
