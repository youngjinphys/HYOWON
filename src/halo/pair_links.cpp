#include "hyowon/halo/pair_links.hpp"

#include <algorithm>
#include <limits>
#include <utility>
#include <vector>

namespace hyowon::halo {

PairLinkSet link_pair(
    const std::vector<PairLinkHalo>& earlier,
    const std::vector<PairLinkHalo>& later) {
    // (ParticleID, later candidate), sorted for the lookup below.
    std::vector<std::pair<core::ParticleId, std::size_t>> later_members;
    std::size_t later_member_count = 0;
    for (const auto& halo : later) later_member_count += halo.particle_ids.size();
    later_members.reserve(later_member_count);
    for (std::size_t id = 0; id < later.size(); ++id) {
        for (const core::ParticleId particle : later[id].particle_ids) {
            later_members.emplace_back(particle, id);
        }
    }
    std::sort(later_members.begin(), later_members.end());

    constexpr std::size_t none = std::numeric_limits<std::size_t>::max();
    PairLinkSet result;
    // Position in result.links of the primary link of each later candidate.
    std::vector<std::size_t> primary(later.size(), none);
    std::vector<std::size_t> matches;
    for (std::size_t earlier_id = 0; earlier_id < earlier.size(); ++earlier_id) {
        const PairLinkHalo& halo = earlier[earlier_id];
        matches.clear();
        for (const core::ParticleId particle : halo.particle_ids) {
            const auto found = std::lower_bound(
                later_members.begin(), later_members.end(),
                std::pair{particle, std::size_t{0}});
            if (found != later_members.end() && found->first == particle) {
                matches.push_back(found->second);
            }
        }
        if (matches.empty()) {
            result.unmatched_earlier_candidate_ids.push_back(earlier_id);
            continue;
        }
        std::sort(matches.begin(), matches.end());

        // Larger overlap, then larger mass, then more particles; the candidate
        // with the smaller id was entered first and keeps a remaining tie.
        const auto better_primary = [&](std::size_t shared, const PairLink& rival) {
            if (shared != rival.shared_particle_count) {
                return shared > rival.shared_particle_count;
            }
            const PairLinkHalo& other = earlier[rival.earlier_candidate_id];
            if (halo.mass != other.mass) return halo.mass > other.mass;
            return halo.particle_ids.size() > other.particle_ids.size();
        };
        const std::size_t first_link = result.links.size();
        std::size_t best_shared = 0;
        std::size_t best_count = 0;
        for (auto begin = matches.begin(); begin != matches.end();) {
            const std::size_t later_id = *begin;
            const auto end = std::upper_bound(begin, matches.end(), later_id);
            const auto shared = static_cast<std::size_t>(end - begin);
            begin = end;
            if (shared > best_shared) {
                best_shared = shared;
                best_count = 0;
            }
            if (shared == best_shared) ++best_count;
            if (primary[later_id] == none
                || better_primary(shared, result.links[primary[later_id]])) {
                primary[later_id] = result.links.size();
            }
            result.links.push_back({
                earlier_id,
                later_id,
                shared,
                static_cast<core::Real>(shared)
                    / static_cast<core::Real>(halo.particle_ids.size()),
                static_cast<core::Real>(shared)
                    / static_cast<core::Real>(later[later_id].particle_ids.size()),
            });
        }
        for (std::size_t link = first_link; link < result.links.size(); ++link) {
            const bool best =
                result.links[link].shared_particle_count == best_shared;
            result.links[link].is_unambiguous_forward_match =
                best && best_count == 1;
            result.links[link].is_ambiguous = best && best_count > 1;
        }
    }

    for (std::size_t later_id = 0; later_id < later.size(); ++later_id) {
        if (primary[later_id] == none) {
            result.new_later_candidate_ids.push_back(later_id);
        } else {
            result.links[primary[later_id]]
                .is_primary_earlier_candidate_for_later = true;
        }
    }
    return result;
}

} // namespace hyowon::halo
