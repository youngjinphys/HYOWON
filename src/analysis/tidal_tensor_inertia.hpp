#pragma once

#include "hyowon/math/exact_binary64_product_sum.hpp"

#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>

namespace hyowon::analysis::detail {

using TidalProduct = math::ExactBinary64ProductTerm;

template <typename... Factors>
TidalProduct tidal_product(Factors... factors) {
    return {{factors...}, sizeof...(Factors)};
}

// In this fast path each nonzero binary64 input lies in [2^-200, 2^200]
// in magnitude. Products of degree <= 3 and their nonzero sums are on
// a lattice no finer than 2^-756; their magnitudes stay below 2^610.
// Thus neither intermediate range nor gradual underflow is an issue even
// when long double has binary64 range. The bound covers the at most 16
// expanded terms and their products, not the already-cancelled result.
inline int tidal_coefficient_sign(
    std::initializer_list<TidalProduct> terms, bool fast) {
    if (fast) {
        long double total = 0.0L;
        long double magnitude = 0.0L;
        for (const auto& term : terms) {
            long double product = 1.0L;
            for (std::size_t i = 0; i < term.factor_count; ++i) {
                product *= static_cast<long double>(term.factors[i]);
            }
            total += product;
            magnitude += std::abs(product);
        }
        const long double error =
            128.0L * std::numeric_limits<long double>::epsilon() * magnitude;
        if (std::abs(total) > error) return total > 0.0L ? 1 : -1;
    }
    return math::exact_binary64_product_sum_sign(terms);
}

// Number of eigenvalues strictly above t for the represented symmetric
// matrix of finite entries. With all roots real, Descartes' rule
// is exact for the number of positive roots of det(xI - (T - tI)); zero
// coefficients (including zero roots) do not contribute sign variations.
// Expand the coefficients using the original components, without rounding
// the shifted diagonal or intermediate minors.
inline int tidal_tensor_positive_count(
    double xx, double xy, double xz, double yy, double yz, double zz, double t) {
    if (xy == 0.0 && xz == 0.0 && yz == 0.0) {
        return (xx > t) + (yy > t) + (zz > t);
    }

    bool fast = true;
    for (const double value : {xx, xy, xz, yy, yz, zz, t}) {
        if (value != 0.0 &&
            !(std::abs(value) >= 0x1p-200 && std::abs(value) <= 0x1p200)) {
            fast = false;
        }
    }

    const int c1 = tidal_coefficient_sign({
        tidal_product(-xx), tidal_product(-yy), tidal_product(-zz),
        tidal_product(t), tidal_product(t), tidal_product(t)}, fast);
    const int c2 = tidal_coefficient_sign({
        tidal_product(xx, yy), tidal_product(xx, zz), tidal_product(yy, zz),
        tidal_product(-xy, xy), tidal_product(-xz, xz), tidal_product(-yz, yz),
        tidal_product(-t, xx), tidal_product(-t, xx),
        tidal_product(-t, yy), tidal_product(-t, yy),
        tidal_product(-t, zz), tidal_product(-t, zz),
        tidal_product(t, t), tidal_product(t, t), tidal_product(t, t)}, fast);
    const int c3 = tidal_coefficient_sign({
        tidal_product(-xx, yy, zz),
        tidal_product(-xy, xz, yz), tidal_product(-xy, xz, yz),
        tidal_product(xx, yz, yz), tidal_product(yy, xz, xz),
        tidal_product(zz, xy, xy),
        tidal_product(t, xx, yy), tidal_product(t, xx, zz),
        tidal_product(t, yy, zz),
        tidal_product(-t, xy, xy), tidal_product(-t, xz, xz),
        tidal_product(-t, yz, yz),
        tidal_product(-xx, t, t), tidal_product(-yy, t, t),
        tidal_product(-zz, t, t), tidal_product(t, t, t)}, fast);

    int previous = 1; // monic leading coefficient
    int count = 0;
    for (const int sign : {c1, c2, c3}) {
        if (sign == 0) continue;
        count += (sign != previous);
        previous = sign;
    }
    return count;
}

} // namespace hyowon::analysis::detail
