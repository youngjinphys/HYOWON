#pragma once

#include "hyowon/core/types.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace hyowon::analysis::detail {

// |n| of the mode with integer wave numbers (nx, ny, nz). Modes of equal n^2 get
// the same value, so that a bin edge cannot split a lattice sphere.
inline core::Real mode_radius(
    std::int64_t nx,
    std::int64_t ny,
    std::int64_t nz) noexcept {
    return std::sqrt(static_cast<core::Real>(nx * nx + ny * ny + nz * nz));
}

// |k| at a radius given in units of the fundamental wavenumber 2 pi / L.
inline core::Real wavenumber(
    core::Real radius,
    core::Real box_size) {
    return 2.0 * std::numbers::pi * radius / box_size;
}

// The given fraction of the Nyquist radius N / 2.
inline core::Real nyquist_fraction_radius(
    core::Real fraction,
    int mesh_size) noexcept {
    return fraction * (0.5 * static_cast<core::Real>(mesh_size));
}

// log(upper / lower) for 0 < lower <= upper with a finite quotient, accurate also
// for ratios near one.
template <typename Floating>
inline Floating stable_positive_log_ratio(
    Floating upper,
    Floating lower) {
    static_assert(std::is_floating_point_v<Floating>);
    return std::log1p((upper - lower) / lower);
}

// lower * (upper/lower)^(index/count), from lower at index 0 to upper at count.
inline core::Real logarithmic_bin_edge(
    core::Real lower,
    core::Real upper,
    std::size_t index,
    std::size_t count) {
    if (index == 0) return lower;
    if (index == count) return upper;
    const long double log_span = stable_positive_log_ratio<long double>(
        upper, lower);
    const long double edge = static_cast<long double>(lower) * std::exp(
        log_span * static_cast<long double>(index)
            / static_cast<long double>(count));
    return std::clamp(static_cast<core::Real>(edge), lower, upper);
}

// One representable edge grid owns both shell assignment and publication.
// This avoids disagreeing at rounded interior edges when classification is
// independently reconstructed from logarithms at wider precision.
class PositiveLogBinGrid {
public:
    PositiveLogBinGrid(
        core::Real minimum,
        core::Real maximum,
        int bin_count) {
        if (!std::isfinite(minimum) || !std::isfinite(maximum)
            || minimum <= 0.0 || maximum <= minimum || bin_count <= 0) {
            throw std::invalid_argument(
                "Positive logarithmic bin grid requires finite 0 < minimum < maximum and positive bin_count");
        }
        const std::size_t count = static_cast<std::size_t>(bin_count);
        edges_.resize(count + 1U);
        for (std::size_t index = 0; index <= count; ++index) {
            edges_[index] =
                logarithmic_bin_edge(minimum, maximum, index, count);
            if (index != 0 && !(edges_[index] > edges_[index - 1])) {
                throw std::overflow_error(
                    "Positive logarithmic bin edges are not strictly representable");
            }
        }
    }

    std::size_t bin_count() const noexcept { return edges_.size() - 1U; }

    core::Real edge(std::size_t index) const { return edges_.at(index); }

    // Bins are [edge_i, edge_(i+1)), except that the final bin includes the
    // final edge. Values outside represented support return -1.
    int inclusive_bin_index(core::Real value) const {
        // Written so that a NaN is outside as well.
        if (!(value >= edges_.front() && value <= edges_.back())) return -1;
        if (value == edges_.back()) {
            return static_cast<int>(bin_count() - 1U);
        }
        return static_cast<int>(
            std::upper_bound(edges_.begin(), edges_.end(), value) - edges_.begin()) - 1;
    }

private:
    std::vector<core::Real> edges_;
};

inline long double box_volume_times(core::Real box_size, long double value) {
    return value * box_size * box_size * box_size;
}

// |value|^2 * box_size^3.
inline long double box_volume_times_norm(
    core::Real box_size,
    const std::complex<core::Real>& value) {
    const long double real = value.real();
    const long double imag = value.imag();
    return box_volume_times(box_size, real * real + imag * imag);
}

} // namespace hyowon::analysis::detail
