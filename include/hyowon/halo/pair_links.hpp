#pragma once

#include "hyowon/core/types.hpp"

#include <cstddef>
#include <vector>

namespace hyowon::halo {

// Candidate membership at one epoch; this type has no merger-tree semantics.
struct PairLinkHalo {
    core::Real mass{0.0};
    std::vector<core::ParticleId> particle_ids;
};

struct PairLink {
    std::size_t earlier_candidate_id{0};
    std::size_t later_candidate_id{0};
    std::size_t shared_particle_count{0};
    core::Real earlier_shared_fraction{0.0};
    core::Real later_shared_fraction{0.0};

    // Unique largest-overlap later candidate for this earlier candidate.
    bool is_unambiguous_forward_match{false};

    // Deterministic primary incoming link for this later candidate.
    bool is_primary_earlier_candidate_for_later{false};

    // Equal-largest overlap from one earlier candidate to multiple later candidates.
    bool is_ambiguous{false};
};

struct PairLinkSet {
    // By earlier, then by later candidate.
    std::vector<PairLink> links;
    std::vector<std::size_t> unmatched_earlier_candidate_ids;
    std::vector<std::size_t> new_later_candidate_ids;
};

// Deterministic stable-ParticleID overlap for one snapshot pair, not a merger
// tree. A candidate's id is its position in the catalog, and no ParticleID may
// occur twice in one catalog: FoF components satisfy both.
PairLinkSet link_pair(
    const std::vector<PairLinkHalo>& earlier,
    const std::vector<PairLinkHalo>& later);

} // namespace hyowon::halo
