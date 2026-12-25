#include "hyowon/halo/standard_so_evaluator.hpp"

namespace hyowon::halo {

std::vector<StandardSOSeedEvaluation> evaluate_standard_so(
    const SOContext& context,
    const core::ParticleStore& particles,
    const std::vector<NamedSOSeed>& seeds,
    core::Real scale_factor) {
    std::vector<core::Vec3> centers;
    centers.reserve(seeds.size());
    std::vector<StandardSOSeedEvaluation> result(seeds.size());
    for (std::size_t seed = 0; seed < seeds.size(); ++seed) {
        centers.push_back(seeds[seed].center);
        result[seed].seed = seeds[seed];
    }

    for (std::size_t definition = 0;
         definition < standard_so_mass_requests.size();
         ++definition) {
        const SOMassRequest& request = standard_so_mass_requests[definition];
        const core::Real threshold = request.fixed_overdensity_threshold
            ? *request.fixed_overdensity_threshold
            : bryan_norman_overdensity(context, scale_factor);
        const core::Real reference_density = so_reference_density(
            context, request.reference_density_kind, scale_factor);
        const auto crossings = find_so_crossings(
            context, particles, centers, reference_density, threshold);
        for (std::size_t seed = 0; seed < seeds.size(); ++seed) {
            result[seed].measurements[definition] = {
                reference_density, threshold, crossings[seed]};
        }
    }
    return result;
}

} // namespace hyowon::halo
