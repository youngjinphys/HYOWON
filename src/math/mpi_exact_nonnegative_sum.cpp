#include "hyowon/math/mpi_exact_nonnegative_sum.hpp"

#include "hyowon/math/exact_positive_sum.hpp"
#include "hyowon/runtime/mpi_collective_stage.hpp"
#include "hyowon/runtime/thread_policy.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#ifdef HYOWON_HAS_MPI
#include <mpi.h>
#endif

namespace hyowon::math {
namespace {

ExactPositiveDoubleSum local_sum(
    std::size_t count,
    std::span<const core::Real> explicit_values,
    std::optional<core::Real> uniform_value) {
    ExactPositiveDoubleSum result;
    if (uniform_value) {
        result.add_repeated(*uniform_value, count);
        return result;
    }
    const std::size_t workers = runtime::host_parallel_worker_capacity(count);
    std::vector<ExactPositiveDoubleSum> partial_sums(workers);
#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel for schedule(static) if(workers > 1)
#endif
    for (std::size_t worker = 0; worker < workers; ++worker) {
        const std::size_t end = count * (worker + 1) / workers;
        for (std::size_t index = count * worker / workers; index < end; ++index) {
            partial_sums[worker].add(explicit_values[index]);
        }
    }
    for (const auto& partial : partial_sums) result.combine(partial.limbs());
    return result;
}

} // namespace

core::Real exact_nonnegative_sum(
    std::size_t count,
    std::span<const core::Real> explicit_values,
    std::optional<core::Real> uniform_value,
    int mpi_size) {
    ExactPositiveDoubleSum sum;
    runtime::run_mpi_stage(mpi_size, "Exact sum of masses", [&] {
        sum = local_sum(count, explicit_values, uniform_value);
    });
#ifdef HYOWON_HAS_MPI
    if (mpi_size > 1) {
        // The halves of the limbs cannot overflow in a sum over int ranks.
        constexpr std::size_t limb_count = ExactPositiveDoubleSum::limb_count;
        std::array<std::uint64_t, 2 * limb_count> halves{};
        for (std::size_t index = 0; index < limb_count; ++index) {
            halves[2 * index] = sum.limbs()[index] & 0xffffffffU;
            halves[2 * index + 1] = sum.limbs()[index] >> 32U;
        }
        MPI_Allreduce(
            MPI_IN_PLACE, halves.data(), static_cast<int>(halves.size()),
            MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
        detail::Limbs<limb_count> limbs{};
        for (std::size_t index = 0; index < halves.size(); ++index) {
            detail::add_shifted(limbs, halves[index], 32U * index);
        }
        sum = {};
        sum.combine(limbs);
    }
#endif
    return sum.value();
}

} // namespace hyowon::math
