#pragma once

#include "hyowon/core/loop_failure.hpp"

#include <cstddef>

namespace hyowon::app::nbody_analyze {

template <typename Function>
void parallel_for_indices(std::size_t count, Function&& function) {
    core::LoopFailure failure;
#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel for schedule(dynamic, 1) if(count > 1)
#endif
    for (std::size_t index = 0; index < count; ++index) {
        failure.run(index, [&] { function(index); });
    }
    failure.rethrow();
}

} // namespace hyowon::app::nbody_analyze
