// The start-up check must refuse a thread that does not round to nearest or
// that replaces subnormal numbers by zero, and accept the standard state.
// Subnormal numbers and the workers are tested only on x86, through MXCSR.
#include "hyowon/runtime/thread_policy.hpp"

#include <cfenv>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>

#ifdef __SSE2__
#include <xmmintrin.h>
#endif
#ifdef HYOWON_HAS_OPENMP
#include <omp.h>
#endif

namespace {

#ifdef HYOWON_HAS_OPENMP
constexpr std::size_t threads = 4;
#else
constexpr std::size_t threads = 1;
#endif
int failures = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
}

bool refused() {
    try {
        (void)hyowon::runtime::configure_host_threads(threads, 0);
    } catch (const std::runtime_error& error) {
        if (!std::string_view(error.what()).starts_with("A thread does not round to nearest")) throw;
        return true;
    }
    return false;
}

} // namespace

int main() {
    check(!refused(), "standard state refused");
    for (const int mode : {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
        check(std::fesetround(mode) == 0 && refused(), "rounding mode accepted: " + std::to_string(mode));
        check(std::fesetround(FE_TONEAREST) == 0 && !refused(), "round to nearest refused");
    }
#ifdef __SSE2__
    const unsigned standard = _mm_getcsr();
    // Flush results to zero, read subnormal numbers as zero, and both. The last
    // rounds down in SSE only; std::fesetround also sets the x87 unit.
    for (const unsigned bits : {0x8000U, 0x0040U, 0x8040U, 0x2000U}) {
        _mm_setcsr(standard | bits);
        check(refused(), "MXCSR bits accepted: " + std::to_string(bits));
        _mm_setcsr(standard);
        check(!refused(), "standard state refused after MXCSR bits");
    }
#ifdef HYOWON_HAS_OPENMP
    // Only the workers flush. GNU libgomp keeps their state, so the check must
    // refuse it; LLVM libomp gives them that of the main thread at each
    // parallel region, so accepting is right if they do not flush in the next.
    #pragma omp parallel num_threads(static_cast<int>(threads))
    if (omp_get_thread_num() != 0) _mm_setcsr(standard | 0x8040U);
    if (!refused()) {
        bool flushing = false;
        #pragma omp parallel num_threads(static_cast<int>(threads)) reduction(||:flushing)
        flushing = (_mm_getcsr() & 0x8040U) != 0;
        check(!flushing, "a flushing worker was accepted");
    }
#endif
#endif
    return failures == 0 ? 0 : 1;
}
