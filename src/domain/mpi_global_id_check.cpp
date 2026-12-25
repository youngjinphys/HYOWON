#ifdef HYOWON_HAS_MPI
#include "hyowon/domain/mpi_global_id_check.hpp"

#include "hyowon/runtime/mpi_collective_stage.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <mpi.h>

namespace hyowon {
namespace domain {

namespace {

static_assert(std::is_same_v<core::ParticleId, std::uint64_t>,
              "MPI stable-ID transport requires uint64 ParticleId");

constexpr int id_exchange_tag = 27183;

std::uint64_t mix_id(std::uint64_t value) noexcept {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

} // namespace

void require_globally_unique_particle_ids(
    std::span<const core::ParticleId> local_ids) {
    int rank = 0;
    int size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Fixed chunks in ring order avoid the int limit of MPI_Alltoallv on the
    // total displacement.
    const auto owner = [size](core::ParticleId id) {
        return static_cast<std::size_t>(
            mix_id(id) % static_cast<std::uint64_t>(size));
    };
    std::vector<std::uint64_t> send_counts;
    std::vector<std::uint64_t> send_offsets;
    std::vector<std::uint64_t> recv_counts;
    std::vector<std::uint64_t> recv_offsets;
    runtime::run_mpi_stage(size, "Global ParticleID rank-table allocation", [&] {
        const auto rank_count = static_cast<std::size_t>(size);
        send_counts.assign(rank_count, 0);
        send_offsets.assign(rank_count, 0);
        recv_counts.assign(rank_count, 0);
        recv_offsets.assign(rank_count, 0);
    });
    for (const core::ParticleId id : local_ids) ++send_counts[owner(id)];
    MPI_Alltoall(
        send_counts.data(), 1, MPI_UINT64_T,
        recv_counts.data(), 1, MPI_UINT64_T,
        MPI_COMM_WORLD);
    std::exclusive_scan(
        send_counts.begin(), send_counts.end(), send_offsets.begin(),
        std::uint64_t{0});
    std::exclusive_scan(
        recv_counts.begin(), recv_counts.end(), recv_offsets.begin(),
        std::uint64_t{0});

    std::uint64_t max_peer_count = std::max(
        *std::max_element(send_counts.begin(), send_counts.end()),
        *std::max_element(recv_counts.begin(), recv_counts.end()));
    MPI_Allreduce(
        MPI_IN_PLACE, &max_peer_count, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);

    std::vector<core::ParticleId> bucket;
    std::vector<core::ParticleId> send_order;
    runtime::run_mpi_stage(size, "Global ParticleID workspace allocation", [&] {
        bucket.resize(recv_offsets.back() + recv_counts.back());
        send_order.resize(local_ids.size());
    });
    for (const core::ParticleId id : local_ids) {
        send_order[send_offsets[owner(id)]++] = id;
    }
    for (std::size_t peer = 0; peer < send_offsets.size(); ++peer) {
        send_offsets[peer] -= send_counts[peer];
    }

    constexpr std::uint64_t chunk = global_id_exchange_chunk_records;
    for (int offset = 0; offset < size; ++offset) {
        const int destination = (rank + offset) % size;
        const int source = (rank - offset + size) % size;
        const std::uint64_t send_count =
            send_counts[static_cast<std::size_t>(destination)];
        const std::uint64_t recv_count =
            recv_counts[static_cast<std::size_t>(source)];
        const core::ParticleId* const send_begin = send_order.data()
            + send_offsets[static_cast<std::size_t>(destination)];
        core::ParticleId* const recv_begin = bucket.data()
            + recv_offsets[static_cast<std::size_t>(source)];
        for (std::uint64_t begin = 0; begin < max_peer_count; begin += chunk) {
            const std::uint64_t sent = std::min(begin, send_count);
            const std::uint64_t received = std::min(begin, recv_count);
            MPI_Sendrecv(
                send_begin + sent,
                static_cast<int>(std::min(chunk, send_count - sent)),
                MPI_UINT64_T,
                destination,
                id_exchange_tag,
                recv_begin + received,
                static_cast<int>(std::min(chunk, recv_count - received)),
                MPI_UINT64_T,
                source,
                id_exchange_tag,
                MPI_COMM_WORLD,
                MPI_STATUS_IGNORE);
        }
    }

    std::sort(bucket.begin(), bucket.end());
    int duplicate = std::adjacent_find(bucket.begin(), bucket.end()) != bucket.end();
    MPI_Allreduce(MPI_IN_PLACE, &duplicate, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (duplicate != 0) {
        throw std::invalid_argument(
            "Duplicate stable ParticleID detected across MPI ranks");
    }
}

} // namespace domain
} // namespace hyowon
#endif
