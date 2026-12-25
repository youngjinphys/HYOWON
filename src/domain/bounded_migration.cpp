#include "hyowon/domain/bounded_migration.hpp"

#include "hyowon/runtime/mpi_collective_stage.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <type_traits>
#include <vector>

#ifdef HYOWON_HAS_MPI
#include <mpi.h>
#endif

namespace hyowon::domain {

#ifdef HYOWON_HAS_MPI
namespace {

constexpr int particle_exchange_tag = 1;

// The most records in one message; a larger transfer takes several rounds.
constexpr std::uint64_t round_records = std::numeric_limits<int>::max();

// Datatype of a particle record that starts `offset` bytes into an element of
// `extent` bytes.
template <class Particle>
MPI_Datatype make_particle_datatype(std::size_t offset, std::size_t extent) {
    static_assert(std::is_same_v<core::Real, double>);
    static_assert(std::is_same_v<core::ParticleId, std::uint64_t>);
    static_assert(std::is_standard_layout_v<Particle>);
    constexpr std::size_t real_fields = offsetof(Particle, id) / sizeof(core::Real);
    static_assert(sizeof(Particle)
                  == real_fields * sizeof(core::Real) + sizeof(core::ParticleId));

    const int lengths[]{static_cast<int>(real_fields), 1};
    const MPI_Aint displacements[]{
        static_cast<MPI_Aint>(offset),
        static_cast<MPI_Aint>(offset + offsetof(Particle, id))};
    const MPI_Datatype types[]{MPI_DOUBLE, MPI_UINT64_T};
    MPI_Datatype fields = MPI_DATATYPE_NULL;
    MPI_Datatype element = MPI_DATATYPE_NULL;
    MPI_Type_create_struct(2, lengths, displacements, types, &fields);
    MPI_Type_create_resized(fields, 0, static_cast<MPI_Aint>(extent), &element);
    MPI_Type_free(&fields);
    MPI_Type_commit(&element);
    return element;
}

template <class RoutedRecord>
auto exchange_records_bounded(
    std::span<const RoutedRecord> sorted_routed,
    int size) {
    using Payload = decltype(RoutedRecord::particle);
    static_assert(std::is_standard_layout_v<RoutedRecord>);

    std::vector<std::uint64_t> send_counts;
    std::vector<std::uint64_t> send_offsets;
    std::vector<std::uint64_t> receive_counts;
    std::vector<std::uint64_t> receive_offsets;
    std::vector<MPI_Request> requests;
    runtime::run_mpi_stage(size, "Bounded particle routing/count allocation", [&] {
        const auto ranks = static_cast<std::size_t>(size);
        send_counts.assign(ranks, 0);
        send_offsets.assign(ranks, 0);
        receive_counts.assign(ranks, 0);
        receive_offsets.assign(ranks, 0);
        requests.reserve(2 * ranks);
        for (const auto& route : sorted_routed) {
            ++send_counts[static_cast<std::size_t>(route.destination_rank)];
        }
        std::exclusive_scan(
            send_counts.begin(), send_counts.end(), send_offsets.begin(),
            std::uint64_t{0});
    });

    MPI_Alltoall(
        send_counts.data(), 1, MPI_UINT64_T,
        receive_counts.data(), 1, MPI_UINT64_T,
        MPI_COMM_WORLD);

    std::vector<Payload> received;
    runtime::run_mpi_stage(size, "Bounded particle receive storage allocation", [&] {
        std::exclusive_scan(
            receive_counts.begin(), receive_counts.end(), receive_offsets.begin(),
            std::uint64_t{0});
        received.resize(receive_offsets.back() + receive_counts.back());
    });

    MPI_Datatype payload_type =
        make_particle_datatype<Payload>(0, sizeof(Payload));
    MPI_Datatype routed_type = make_particle_datatype<Payload>(
        offsetof(RoutedRecord, particle), sizeof(RoutedRecord));

    // Sender and receiver derive the same messages from the exchanged count, so
    // a rank takes part only in the rounds of its own peers.
    const auto message_records = [](std::uint64_t records, std::uint64_t begin) {
        return records <= begin
            ? 0 : static_cast<int>(std::min(records - begin, round_records));
    };
    std::uint64_t largest_count = 0;
    for (std::size_t peer = 0; peer < send_counts.size(); ++peer) {
        largest_count = std::max(
            {largest_count, send_counts[peer], receive_counts[peer]});
    }
    for (std::uint64_t begin = 0; begin < largest_count; begin += round_records) {
        requests.clear();
        for (int source = 0; source < size; ++source) {
            const auto index = static_cast<std::size_t>(source);
            const int count = message_records(receive_counts[index], begin);
            if (count == 0) continue;
            MPI_Irecv(
                received.data() + receive_offsets[index] + begin,
                count, payload_type, source, particle_exchange_tag,
                MPI_COMM_WORLD, &requests.emplace_back());
        }
        for (int destination = 0; destination < size; ++destination) {
            const auto index = static_cast<std::size_t>(destination);
            const int count = message_records(send_counts[index], begin);
            if (count == 0) continue;
            MPI_Isend(
                sorted_routed.data() + send_offsets[index] + begin,
                count, routed_type, destination, particle_exchange_tag,
                MPI_COMM_WORLD, &requests.emplace_back());
        }
        MPI_Waitall(
            static_cast<int>(requests.size()), requests.data(),
            MPI_STATUSES_IGNORE);
    }
    MPI_Type_free(&payload_type);
    MPI_Type_free(&routed_type);
    return received;
}

} // namespace

std::vector<ExchangeParticle> exchange_migration_bounded(
    std::vector<RoutedExchangeParticle>& sorted_routed,
    int size) {
    auto received = exchange_records_bounded(
        std::span<const RoutedExchangeParticle>(sorted_routed), size);
    std::vector<RoutedExchangeParticle>().swap(sorted_routed);
    return received;
}

std::vector<GhostExchangeParticle> exchange_routed_ghosts_bounded(
    std::span<const RoutedGhostExchangeParticle> sorted_routed,
    int size) {
    return exchange_records_bounded(sorted_routed, size);
}
#endif

} // namespace hyowon::domain
